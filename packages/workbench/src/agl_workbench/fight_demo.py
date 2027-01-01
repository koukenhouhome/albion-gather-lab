"""Check the acceptance demo of self-defence against its records (Issue #141).

    uv run python -m agl_workbench.fight_demo --from 2027-01-02 --run RUN_ID [--run RUN_ID ...]

ADR 0001, completion condition 5 of v0.3: ten fights won, at least three kinds of creature, nobody
playing for the agent, and after every fight it goes back and gathers at least one node. The rounds
may be spread over several runs of the workbench; name each one that is part of the demo.

It prints a Markdown table with one row per fight, ready for `docs/trials/`, then the totals, what
ended each run of the agent, and whether the inputs match the decisions. A fight counts when

- the agent saw it begin and saw it end (`fight_began`, `fight_over`), and struck back or first;
- the character was not knocked down in it;
- gathering went on (`resume_gathering`) and a node was finished before the next fight.

What the records cannot show: that the target died. The last blow often takes several hundred, and
the target frame is gone before an empty bar is read. Such fights are counted, and listed with their
time, so that somebody looks at the recording. That the creatures' entries in the archive are right
is for the eye as well.

Exit status: 0 when the numbers are reached and nothing speaks against them, 1 when not, 2 when the
records cannot be read.
"""

import argparse
import datetime
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Final

from agl_agent.policy import DefenceRule, FightRule
from agl_contracts import (
    Actor,
    AuditKind,
    AuditOutcome,
    DecisionKind,
    DecisionRecord,
    InputAudit,
    Issuer,
    Record,
    read_jsonl,
)
from agl_contracts.assets import DATA_ROOT_ENV
from agl_io.input import AuditLog
from agl_workbench import decisions
from agl_workbench.fight_report import read_log
from agl_workbench.fight_shadow import FightRecord
from agl_workbench.reconcile import Reconciliation, days, match

WINS: Final = 10
KINDS: Final = 3
BEFORE_NS: Final = 3 * 10**9
"""The bars show a fight a moment before the agent writes down that it began."""
START_NS: Final = 30 * 10**9
"""The agent takes the lease this long before its first decision at most."""
STRIKE: Final = re.compile(r"strike back with (\w+)$")
NO_FAULT: Final = ("human_input", "emergency_stop")
"""The user took over: neither a success nor a failure (Issue #141)."""
AFTER_A_WIN: Final = (DefenceRule.TOO_MANY_FIGHTS,)
"""After a fight that is over this ends a run as it should: no failure, and no success either."""


class Outcome(StrEnum):
    COUNTS = "counts"
    NO_ORE = "no node before the next fight or the end"
    NOT_FOUGHT = "over without an attack"
    KNOCKED_DOWN = "knocked down"
    CUT_OFF = "cut off"
    """The user, or whoever stopped the agent, ended the run in the middle."""
    HANDED_BACK = "handed back"


@dataclass(slots=True)
class DemoFight:
    run_id: str
    began: DecisionRecord
    keys: Counter[str] = field(default_factory=Counter[str])
    """Attack keys that went out."""
    struck_first: bool = False
    over: DecisionRecord | None = None
    resumed: DecisionRecord | None = None
    ore: DecisionRecord | None = None
    knocked_down: bool = False
    handed_back: str | None = None
    """The reason, when the run ended in this fight or before the next node."""
    looks: list[FightRecord] = field(default_factory=list[FightRecord])
    """What the shadow mode wrote down meanwhile."""

    @property
    def outcome(self) -> Outcome:
        if self.knocked_down:
            return Outcome.KNOCKED_DOWN
        if self.over is None:
            return Outcome.HANDED_BACK if self._gave_up else Outcome.CUT_OFF
        if not self.keys and not self.struck_first:
            return Outcome.NOT_FOUGHT
        ended = (self.handed_back or "").split(":")[0]
        if self.resumed is None and self._gave_up and ended not in AFTER_A_WIN:
            return Outcome.HANDED_BACK  # won, but it did not go back to gathering
        return Outcome.NO_ORE if self.resumed is None or self.ore is None else Outcome.COUNTS

    @property
    def _gave_up(self) -> bool:
        """It handed back of its own accord, not because the user took over."""
        why = self.handed_back
        return why is not None and not any(reason in why for reason in NO_FAULT)

    @property
    def names(self) -> set[str]:
        """The creatures the archive knew by name."""
        return {name for look in self.looks if (name := getattr(look, "target_name", None))}

    @property
    def targets(self) -> dict[str, int]:
        """Each creature seen, with the least health it was seen with."""
        least: dict[str, int] = {}
        names: dict[int, str] = {}
        for look in self.looks:
            target = look.reading.target
            if target is None or target.hp.maximum is None or target.hp.current is None:
                continue
            name = getattr(look, "target_name", None)
            if name is not None:
                names[target.hp.maximum] = name
        for look in self.looks:
            target = look.reading.target
            if target is None or target.hp.maximum is None or target.hp.current is None:
                continue
            name = names.get(target.hp.maximum, f"{target.hp.maximum} hp")
            least[name] = min(least.get(name, target.hp.current), target.hp.current)
        return least

    @property
    def seen_dead(self) -> bool:
        return bool(self.targets) and all(left == 0 for left in self.targets.values())

    @property
    def own_health(self) -> list[int]:
        found = (look.reading.hp for look in self.looks)
        return [hp.current for hp in found if hp is not None and hp.current is not None]


@dataclass(frozen=True, slots=True)
class Demo:
    fights: tuple[DemoFight, ...]
    ends: tuple[tuple[str, str], ...]
    """Run and reason of every hand-back."""
    claude_inputs: int
    """Input requests of Claude's while the agent was at work."""
    matched: Reconciliation

    @property
    def counted(self) -> list[DemoFight]:
        return [fight for fight in self.fights if fight.outcome is Outcome.COUNTS]

    @property
    def kinds(self) -> list[str]:
        """By name only: one nobody has named yet may be a creature of another fight."""
        return sorted({name for fight in self.counted for name in fight.names})

    def problems(self) -> list[str]:
        """What speaks against the demo, in words."""
        found: list[str] = []
        if len(self.counted) < WINS:
            found.append(f"{len(self.counted)} of {WINS} fights")
        if len(self.kinds) < KINDS:
            found.append(f"{len(self.kinds)} of {KINDS} kinds of creature")
        bad = (Outcome.HANDED_BACK, Outcome.KNOCKED_DOWN, Outcome.NOT_FOUGHT)
        found.extend(
            f"fight {number}: {fight.outcome.value}"
            for number, fight in enumerate(self.fights, start=1)
            if fight.outcome in bad
        )
        if self.claude_inputs:
            found.append(f"{self.claude_inputs} inputs of Claude's while the agent was at work")
        if not self.matched.clean:
            found.append("inputs and decisions do not match (see agl_workbench.reconcile)")
        return found


def find_fights(
    records: Iterable[DecisionRecord], sent: frozenset[str], looks: Iterable[FightRecord]
) -> list[DemoFight]:
    """The fights between one start of the agent and its end, from its decisions in order. `sent`
    are the intents that were carried out."""
    found: list[DemoFight] = []
    current: DemoFight | None = None
    for record in records:
        rule = record.reason.split(":")[0]
        if rule == DefenceRule.FIGHT_BEGAN:
            current = DemoFight(
                record.snapshot.run_id,
                record,
                struck_first=record.reason.endswith("the agent struck first"),
            )
            found.append(current)
        elif current is None:
            continue
        elif (key := STRIKE.match(record.decision)) is not None:
            if record.intent_id in sent:
                current.keys[key.group(1)] += 1
        elif rule == FightRule.FIGHT_OVER:
            current.over = record
        elif rule == DefenceRule.KNOCKED_DOWN:
            current.knocked_down = True
        elif rule == DefenceRule.RESUME_GATHERING:
            current.resumed = current.resumed or record  # later ones follow something else
        elif record.kind is DecisionKind.NODE_DONE:
            if current.resumed is not None and current.ore is None:
                current.ore = record
        elif record.kind is DecisionKind.HAND_BACK:
            if current.ore is None:
                current.handed_back = record.reason
            current = None
    every = sorted(looks, key=lambda look: look.reading.ts.monotonic_ns)
    for number, fight in enumerate(found, start=1):
        after = found[number] if number < len(found) else None
        before = found[number - 2].over if number > 1 else None
        first = _at(fight.began) - BEFORE_NS
        if before is not None:
            first = max(first, _at(before) + 1)
        last = _at(fight.over) if fight.over is not None else None
        if after is not None:
            limit = _at(after.began) - BEFORE_NS
            last = limit if last is None else last
        fight.looks = [
            look
            for look in every
            if first <= look.reading.ts.monotonic_ns
            and (last is None or look.reading.ts.monotonic_ns <= last)
        ]
    return found


def check(data_root: Path, first: datetime.date, last: datetime.date, runs: Sequence[str]) -> Demo:
    """Read the logs of these days and judge the named runs. Raises `ValueError` for a run nobody
    wrote down and for lines that cannot be read."""
    if last < first:
        raise ValueError(f"the range ends ({last}) before it starts ({first})")
    audit_log = AuditLog(data_root / "audit")
    audits: list[Record] = []
    records: list[Record] = []
    for day in days(first, last):
        audits.extend(_read(audit_log.path_for(day)))
        records.extend(_read(decisions.path_for(data_root / "decisions", day)))
    sent = frozenset(
        audit.intent.intent_id
        for audit in audits
        if isinstance(audit, InputAudit)
        and audit.kind is AuditKind.ACTION
        and audit.intent is not None
        and audit.outcome is AuditOutcome.EXECUTED
    )
    fights: list[DemoFight] = []
    ends: list[tuple[str, str]] = []
    claude_inputs = 0
    for run in runs:
        mine = [
            record
            for record in records
            if isinstance(record, DecisionRecord)
            and record.decider is Issuer.AGENT
            and record.snapshot.run_id == run
        ]
        if not mine:
            raise ValueError(f"no decision of the agent's in run {run} from {first} to {last}")
        looks = read_log(data_root / "fights", first, last, run)
        there = _of_run(audits, mine)
        spells = _spells(there, _at(mine[0]), _at(mine[-1]))
        for began, ended in spells:
            # The hand-back is written once the lease is gone, so a start owns what comes before
            # the next one.
            part = [r for r in mine if began <= _at(r) < ended]
            fights.extend(find_fights(part, sent, looks))
        ends.extend((run, r.reason) for r in mine if r.kind is DecisionKind.HAND_BACK)
        claude_inputs += _claude_inputs(there, _leases(there), _at(mine[0]), _at(mine[-1]))
    return Demo(tuple(fights), tuple(ends), claude_inputs, match(audits, records, decider=None))


def _of_run(audits: Iterable[Record], mine: Iterable[DecisionRecord]) -> list[InputAudit]:
    """The audit lines written by the workbench that ran the agent. They do not name the run, and
    monotonic times start again with the computer, so go by when that process's session began."""
    lines = [audit for audit in audits if isinstance(audit, InputAudit)]
    intents = {record.intent_id for record in mine if record.intent_id is not None}
    began = {
        _session_start(a) for a in lines if a.intent is not None and a.intent.intent_id in intents
    }
    return [a for a in lines if _session_start(a) in began]


def _session_start(audit: InputAudit) -> int:
    return audit.ts.monotonic_ns - audit.ts.session_ns


def _leases(audits: Iterable[Record]) -> list[tuple[int, int | None]]:
    """When the agent held the input lease; None: to the end of the log."""
    leases: list[tuple[int, int | None]] = []
    began: int | None = None
    for audit in audits:
        if not isinstance(audit, InputAudit) or audit.kind is not AuditKind.LEASE:
            continue
        at = audit.ts.monotonic_ns
        if audit.outcome is AuditOutcome.GRANTED:
            began = at if audit.actor is Actor.AGENT else None
        elif began is not None and audit.outcome is not AuditOutcome.DENIED:
            leases.append((began, at))
            began = None
    if began is not None:
        leases.append((began, None))
    return leases


def _spells(audits: Iterable[Record], first: int, last: int) -> list[tuple[int, int]]:
    """From each start of the agent to the next, within one run of the workbench: a node gathered
    after another start does not belong to the fight before it."""
    starts = [began for began, _ in _leases(audits) if first - START_NS <= began <= last]
    marks = [min(first, *starts) if starts else first, *starts[1:], last + 1]
    return list(pairwise(marks))


def _claude_inputs(
    audits: Iterable[Record], leases: Sequence[tuple[int, int | None]], first: int, last: int
) -> int:
    """Input requests of Claude's, refused ones too, while the agent held the lease in this run."""
    count = 0
    for audit in audits:
        if (
            isinstance(audit, InputAudit)
            and audit.kind is AuditKind.ACTION
            and audit.intent is not None
            and audit.intent.issuer is Issuer.CLAUDE
            and first <= (at := audit.ts.monotonic_ns) <= last
        ):
            count += any(b <= at and (e is None or at <= e) for b, e in leases)
    return count


def _at(record: DecisionRecord) -> int:
    return record.ts.monotonic_ns


def _read(path: Path) -> list[Record]:
    return list(read_jsonl(path)) if path.exists() else []


# --- the report ------------------------------------------------------------------------------

HEADER: Final = (
    "次",
    "运行，会话秒",
    "怪物（见到的最低血量）",
    "谁先动手",
    "自己的血量：前，最低",
    "用时",
    "按键",
    "多久恢复采矿",
    "多久采完一个矿",
    "结果",
)
RESULTS: Final = {
    Outcome.COUNTS: "成功",
    Outcome.NO_ORE: "不算：下一场或结束之前没有采完矿",
    Outcome.NOT_FOUGHT: "失败：没有还手",
    Outcome.KNOCKED_DOWN: "失败：被打倒",
    Outcome.CUT_OFF: "不算：中途被停下",
    Outcome.HANDED_BACK: "失败：自己交还",
}


def table(demo: Demo) -> str:
    rows = [HEADER, ("---",) * len(HEADER)]
    for number, fight in enumerate(demo.fights, start=1):
        rows.append(_row(number, fight))
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _row(number: int, fight: DemoFight) -> tuple[str, ...]:
    health = fight.own_health
    result = RESULTS[fight.outcome]
    if fight.outcome is Outcome.COUNTS and not fight.seen_dead:
        result += "，看录像确认打死"
    return (
        str(number),
        f"`{fight.run_id}` {fight.began.ts.session_ns / 1e9:.0f}",
        "、".join(f"{name}（{left}）" for name, left in fight.targets.items()) or "没有读到",
        "agent" if fight.struck_first else "怪",
        f"{health[0]}，{min(health)}" if health else "没有读到",
        _between(fight.began, fight.over),
        "、".join(f"{key} {times} 次" for key, times in sorted(fight.keys.items())) or "没有",
        _between(fight.over, fight.resumed),
        _between(fight.over, fight.ore),
        result,
    )


def _between(first: DecisionRecord | None, then: DecisionRecord | None) -> str:
    return "-" if first is None or then is None else f"{(_at(then) - _at(first)) / 1e9:.1f} 秒"


def report(demo: Demo) -> str:
    unsure = [
        str(number)
        for number, fight in enumerate(demo.fights, start=1)
        if fight.outcome is Outcome.COUNTS and not fight.seen_dead
    ]
    problems = demo.problems()
    lines = [
        table(demo),
        "",
        f"成功 {len(demo.counted)} 场（要 {WINS}），{len(demo.kinds)} 种怪（要 {KINDS}）："
        + ("、".join(demo.kinds) or "无"),
        "没有看到血量归零、要看录像确认的场次：" + ("、".join(unsure) or "无"),
        f"agent 工作时 Claude 的输入：{demo.claude_inputs} 次",
        f"对账：对上 {demo.matched.matched} 条，" + ("一致" if demo.matched.clean else "不一致"),
        "交还：" + ("，".join(f"`{run}` {why}" for run, why in demo.ends) or "无"),
        "结论：" + ("数字达到了" if not problems else "还没有达到：" + "，".join(problems)),
    ]
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_workbench.fight_demo",
        description="Check the acceptance demo of self-defence against its records (Issue #141).",
    )
    day = datetime.date.fromisoformat
    parser.add_argument("--from", dest="first", type=day, required=True, help="YYYY-MM-DD")
    parser.add_argument("--to", dest="last", type=day, help="default: the first day")
    parser.add_argument(
        "--run", dest="runs", action="append", required=True, help="a run of the workbench"
    )
    parser.add_argument("--data-root", type=Path, help=f"default: ${DATA_ROOT_ENV}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = args.data_root or os.environ.get(DATA_ROOT_ENV)
    if root is None:
        print(f"{DATA_ROOT_ENV} is not set; name the directory with --data-root", file=sys.stderr)
        return 2
    try:
        demo = check(
            Path(root), args.first, args.last or args.first, list(dict.fromkeys(args.runs))
        )
    except (OSError, ValueError) as error:
        print(f"cannot read the records: {error}", file=sys.stderr)
        return 2
    print(report(demo))
    return 1 if demo.problems() else 0


if __name__ == "__main__":
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    sys.exit(main())
