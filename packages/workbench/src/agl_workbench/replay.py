"""Replay Claude's decisions through the rule agent and compare them (Issue #90; ADR 0001, v0.2
completion condition 4).

    uv run --group detect python -m agl_workbench.replay --from 2026-12-23
        [--to 2026-12-24] [--run RUN_ID] [--save-sample FILE]
    uv run python -m agl_workbench.replay --sample FILE     # no pictures, no detector

A record-and-replay test: what Claude saw goes into the rule agent's state machine
(`agl_agent.policy`), and the two decisions are compared by meaning, not pixel by pixel.

- Input decisions: a fresh machine takes one step on the snapshot in the record and the nodes the
  detector finds in the snapshot's saved frame. They agree when the agent clicks too and Claude's
  click lies in the box of the node the agent picked.
- `node_done`: the machine runs over the decision's clip (Issue #55). They agree when it judges the
  node used up as well, later than the first frame Claude cited (which shows the gathering).
- Everything else (waits, hand-backs, input that is not a single click) is not compared.

The replay is open loop: the recorded game does not answer to what the agent decides, so each
record is judged on its own and the machine's memory (blacklist, detours) starts empty.

`KNOWN_DIFFERENCES` lists the reviewed disagreements. They are still reported, and do not fail the
command; one that no longer differs does, so that the list stays true.

Exit status: 0 when every compared decision agrees or is a known difference, 1 when one does not
(or a known difference is out of date, or a picture is missing), 2 when the replay cannot run.
"""

import argparse
import datetime
import math
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from agl_agent.nodes import NodeDetector, observe_frame
from agl_agent.policy import Click, GatherMachine, GatherParams, Note, Sight
from agl_agent.state import GAME_TREE, classify_frame, load_frame
from agl_contracts import (
    ClientBox,
    ClientPoint,
    DecisionKind,
    DecisionRecord,
    DetectedNode,
    InputAudit,
    Issuer,
    MouseClick,
    NodeObservations,
    Record,
    SessionClock,
    StateSnapshot,
    Timestamp,
    read_jsonl,
    write_jsonl,
)
from agl_contracts.assets import DATA_ROOT_ENV, MANIFEST_PATH
from agl_io.input import AuditLog
from agl_workbench import decisions
from agl_workbench.detector import node_detector
from agl_workbench.evidence import CLIP_INDEX, clip_dir, frame_path
from agl_workbench.frames import read_clip_index
from agl_workbench.reconcile import days


@dataclass(frozen=True, slots=True)
class KnownDifference:
    """A reviewed click where the agent picks another node than Claude did."""

    agent_at: ClientPoint
    """A place on the node the agent picks: picking any other node is a new difference."""
    reason: str


KNOWN_DIFFERENCES: Final[Mapping[str, KnownDifference]] = {
    "decision-0b960b883597": KnownDifference(
        ClientPoint(x=906, y=677),
        "Claude meant to click the nearest node but clicked one 307 px from the character; the "
        "agent picks the one 214 px away, which the picture confirms is nearer (user, 2026-12-24, "
        "Issue #90)",
    ),
}
"""Reviewed disagreements by decision id, and why each is accepted."""

REPLAY_PARAMS: Final = GatherParams(round_grace_s=3.0)
"""The agent's own settings but one. Clips are JPEG, which washes out the cast bar: the state tree
loses `gathering` for up to about 2 s of every round (`gather_bar_rail` falls from 1.0 to 0.1; the
PNG frames of the same moments read 1.0). With the live 1 s the machine takes that for the end of
the round and clicks on; 2 s and more judge all three clips of #41 right (Issue #90)."""


class ReplayError(Exception):
    """The replay cannot run at all; the message says why."""


@dataclass(frozen=True, slots=True)
class Look:
    """One frame as the agent sees it."""

    snapshot: StateSnapshot
    nodes: NodeObservations


@dataclass(frozen=True, slots=True)
class Case:
    """One decision of Claude's and what the agent is shown to decide the same."""

    record: DecisionRecord
    request: InputAudit | None = None
    """The input request an input decision led to: the record does not hold the click's place."""
    looks: tuple[Look, ...] = ()
    missing: str | None = None
    """What is not on disk, when that keeps the decision from being replayed."""


class Outcome(StrEnum):
    AGREES = "agrees"
    DIFFERS = "DIFFERS"
    KNOWN = "differs (known)"
    OUT_OF_DATE = "KNOWN DIFFERENCE IS GONE"
    MISSING = "MISSING"
    SKIPPED = "not compared"


FAILURES: Final = frozenset({Outcome.DIFFERS, Outcome.OUT_OF_DATE, Outcome.MISSING})


@dataclass(frozen=True, slots=True)
class Verdict:
    record: DecisionRecord
    outcome: Outcome
    claude: str
    agent: str
    why: str = ""
    picked: ClientBox | None = None
    """The box of the node the agent clicks, when it clicks one."""


def replay(
    case: Case,
    known: Mapping[str, KnownDifference] = KNOWN_DIFFERENCES,
    params: GatherParams = REPLAY_PARAMS,
) -> Verdict:
    """Let the agent decide on what Claude saw, and compare."""
    record = case.record
    if case.missing is not None:
        return Verdict(record, Outcome.MISSING, record.decision, "-", case.missing)
    match record.kind:
        case DecisionKind.INPUT:
            verdict = _replay_input(case, params)
        case DecisionKind.NODE_DONE:
            verdict = _replay_node_done(case, params)
        case _:
            why = f"{record.kind.value} decisions are not compared"
            return Verdict(record, Outcome.SKIPPED, record.decision, "-", why)
    difference = known.get(record.decision_id)
    if difference is None or verdict.outcome is Outcome.SKIPPED:
        return verdict
    if verdict.outcome is Outcome.DIFFERS:
        if verdict.picked is None or not _inside(difference.agent_at, verdict.picked):
            at = difference.agent_at
            why = f"{verdict.why}; the known difference is the agent clicking ({at.x}, {at.y})"
            return Verdict(record, Outcome.DIFFERS, verdict.claude, verdict.agent, why)
        why = f"{verdict.why}; known: {difference.reason}"
        return Verdict(record, Outcome.KNOWN, verdict.claude, verdict.agent, why)
    why = f"remove {record.decision_id} from KNOWN_DIFFERENCES"
    return Verdict(record, Outcome.OUT_OF_DATE, verdict.claude, verdict.agent, why)


def _replay_input(case: Case, params: GatherParams) -> Verdict:
    record = case.record
    at = clicked(case.request)
    if at is None:
        why = "not a single click"
        return Verdict(record, Outcome.SKIPPED, record.decision, "-", why)
    look = case.looks[0]
    claude = f"click ({at.x}, {at.y})"
    machine = GatherMachine(look.snapshot.ts, params)
    # The snapshot is the recorded one, so both decide on the same state (ADR 0001).
    step = machine.step(Sight(look.snapshot, look.nodes, new_frame=True))
    click = next((d for d in step.decisions if isinstance(d, Click)), None)
    if click is None:
        agent = "; ".join(_describe(d) for d in step.decisions) or "nothing"
        return Verdict(record, Outcome.DIFFERS, claude, agent, "the agent does not click")
    agent = _describe(click)
    picked = next((n for n in look.nodes.nodes if n.box.center == click.at), None)
    if picked is not None and _inside(at, picked.box):
        return Verdict(record, Outcome.AGREES, claude, agent)
    player = params.player
    why = f"the agent's node is {_distance(click.at, player):.0f} px from the character"
    nearest = min(look.nodes.nodes, key=lambda n: _distance(n.box.center, at), default=None)
    if nearest is not None:
        why += f", the node nearest to Claude's click {_describe_node(nearest, player)}"
    box = None if picked is None else picked.box
    return Verdict(record, Outcome.DIFFERS, claude, agent, why, box)


def _replay_node_done(case: Case, params: GatherParams) -> Verdict:
    record = case.record
    cited = ", ".join(str(ref.frame_id) for ref in record.frames)
    claude = f"node_done (frames {cited})"
    machine = GatherMachine(case.looks[0].snapshot.ts, params)
    first = min(ref.frame_id for ref in record.frames)
    seen, early = "nothing", False
    for look in case.looks:
        # No picture shift: the recorded camera follows Claude's walk, not the agent's. The
        # machine takes an unknown shift for walking, so it does not call itself stuck.
        step = machine.step(Sight(look.snapshot, look.nodes, new_frame=True))
        for decision in step.decisions:
            seen = _describe(decision)
            if not (isinstance(decision, Note) and decision.kind is DecisionKind.NODE_DONE):
                continue
            offset_s = (look.snapshot.ts.monotonic_ns - record.ts.monotonic_ns) / 1e9
            agent = f"node_done at frame {look.nodes.frame.frame_id} ({offset_s:+.1f} s)"
            if look.nodes.frame.frame_id <= first:
                # Perhaps the node before this one: a clip reaches 20 s back.
                seen, early = agent, True
                continue
            return Verdict(record, Outcome.AGREES, claude, agent)
        if step.finish:
            break
    why = "the agent does not judge the node used up in the clip"
    if early:
        why += f" after frame {first}, where Claude still saw it being gathered (too early)"
    return Verdict(record, Outcome.DIFFERS, claude, f"last: {seen}", why)


def clicked(request: InputAudit | None) -> ClientPoint | None:
    """Where the request clicked, when it is one plain click."""
    if request is None or request.intent is None:
        return None
    action = request.intent.action
    return action.at if isinstance(action, MouseClick) else None


def _describe(decision: Click | Note) -> str:
    rule = decision.reason.split(":", 1)[0]
    if isinstance(decision, Click):
        return f"click ({decision.at.x}, {decision.at.y}) [{rule}]"
    return f"{decision.kind.value} [{rule}]"


def _describe_node(node: DetectedNode, player: ClientPoint) -> str:
    centre = node.box.center
    return (
        f"{_distance(centre, player):.0f} px ({node.label} {node.confidence:.2f} at "
        f"({centre.x}, {centre.y}))"
    )


def _inside(point: ClientPoint, box: ClientBox) -> bool:
    return box.x1 <= point.x <= box.x2 and box.y1 <= point.y <= box.y2


def _distance(point: ClientPoint, other: ClientPoint) -> float:
    return math.hypot(point.x - other.x, point.y - other.y)


# --- where the cases come from ---------------------------------------------------------------


def load_cases(
    data_root: Path,
    first: datetime.date,
    last: datetime.date,
    detector: NodeDetector,
    *,
    run_id: str | None = None,
) -> list[Case]:
    """Claude's decisions from `first` to `last` (both included), with what the agent is shown.

    Raises `ValueError` when the range or the directory is wrong or a line cannot be read, and
    `OSError` when a file cannot be opened."""
    if last < first:
        raise ValueError(f"the range ends ({last}) before it starts ({first})")
    if not data_root.is_dir():
        raise ValueError(f"the data directory {data_root} does not exist")
    audit_log = AuditLog(data_root / "audit")
    records: list[DecisionRecord] = []
    requests: dict[str, InputAudit] = {}
    for day in days(first, last):
        for record in _read(decisions.path_for(data_root / "decisions", day)):
            if (
                isinstance(record, DecisionRecord)
                and record.decider is Issuer.CLAUDE
                and run_id in (None, record.snapshot.run_id)
            ):
                records.append(record)
        for record in _read(audit_log.path_for(day)):
            if isinstance(record, InputAudit) and record.intent is not None:
                requests.setdefault(record.intent.intent_id, record)
    clock = SessionClock()
    return [
        _load_case(data_root / "frames", r, requests.get(r.intent_id or ""), detector, clock)
        for r in records
    ]


def _load_case(
    frames_root: Path,
    record: DecisionRecord,
    request: InputAudit | None,
    detector: NodeDetector,
    clock: SessionClock,
) -> Case:
    run_id = record.snapshot.run_id
    if record.kind is DecisionKind.INPUT:
        if request is None:
            return Case(record, missing=f"no audit line for {record.intent_id}")
        if clicked(request) is None:
            return Case(record, request)
        frame = record.snapshot.frame
        assert frame is not None  # the contract asks for it on input decisions
        path = frame_path(frames_root, run_id, frame.frame_id)
        if not path.is_file():
            return Case(record, request, missing=f"no saved frame {path}")
        nodes = observe_frame(detector, load_frame(path, frame.frame_id), clock)
        return Case(record, request, (Look(record.snapshot, nodes),))
    if record.kind is DecisionKind.NODE_DONE:
        directory = clip_dir(frames_root, run_id, record.decision_id)
        if not (directory / CLIP_INDEX).is_file():
            return Case(record, missing=f"no clip {directory}")
        looks: list[Look] = []
        for entry in read_clip_index(directory / CLIP_INDEX):
            if entry.offset_ms > 0 or entry.frame_id is None:
                continue  # Claude had not seen what came after the decision
            if not (directory / entry.file).is_file():
                return Case(record, missing=f"no saved frame {directory / entry.file}")
            looks.append(
                _look(
                    directory / entry.file, entry.frame_id, entry.offset_ms, record, detector, clock
                )
            )
        if not looks:
            return Case(record, missing=f"no frames before the decision in {directory}")
        return Case(record, looks=tuple(looks))
    return Case(record)


def _look(
    path: Path,
    frame_id: int,
    offset_ms: int,
    record: DecisionRecord,
    detector: NodeDetector,
    clock: SessionClock,
) -> Look:
    """A clip frame judged by today's state tree, at the time it was captured."""
    frame = load_frame(path, frame_id)
    run_id = record.snapshot.run_id
    offset_ns = offset_ms * 1_000_000
    snapshot = StateSnapshot(
        snapshot_id=f"{run_id}/clip-{frame_id}",
        run_id=run_id,
        ts=Timestamp(
            monotonic_ns=record.ts.monotonic_ns + offset_ns,
            session_ns=max(0, record.ts.session_ns + offset_ns),
        ),
        tree_version=GAME_TREE.version,
        frame=frame.meta.ref,
        path=classify_frame(frame).path,
        elements=(),  # the agent decides on the path; the sample stays small
    )
    return Look(snapshot, observe_frame(detector, frame, clock))


def _read(path: Path) -> list[Record]:
    return read_jsonl(path) if path.exists() else []


def write_sample(path: Path, cases: Iterable[Case]) -> None:
    """Keep the cases without their pictures: each decision, its input request, then its looks."""

    def lines() -> Iterable[Record]:
        for case in cases:
            if case.missing is not None:
                raise ValueError(f"{case.record.decision_id} cannot be sampled: {case.missing}")
            yield case.record
            if case.request is not None:
                yield case.request
            for look in case.looks:
                yield look.snapshot
                yield look.nodes

    write_jsonl(path, list(lines()))  # a list, so an error leaves no half file


def read_sample(path: Path) -> list[Case]:
    """Cases written by `write_sample`; `ValueError` when the file is not one."""
    cases: list[Case] = []
    snapshot: StateSnapshot | None = None
    for record in read_jsonl(path):
        if isinstance(record, DecisionRecord) and snapshot is None:
            cases.append(Case(record))
            continue
        if not cases:
            raise ValueError(f"{path}: starts with {record.record_type}, not a decision")
        case = cases[-1]
        if isinstance(record, InputAudit) and case.request is None and not case.looks:
            cases[-1] = Case(case.record, record)
        elif isinstance(record, StateSnapshot) and snapshot is None:
            snapshot = record
        elif isinstance(record, NodeObservations) and snapshot is not None:
            look = Look(snapshot, record)
            cases[-1] = Case(case.record, case.request, (*case.looks, look))
            snapshot = None
        else:
            raise ValueError(f"{path}: unexpected {record.record_type} in the sample")
    if snapshot is not None:
        raise ValueError(f"{path}: the last snapshot has no node observations")
    for case in cases:
        kind = case.record.kind
        if kind is DecisionKind.INPUT and case.request is None:
            raise ValueError(f"{path}: {case.record.decision_id} has no input request")
        needs_looks = kind is DecisionKind.NODE_DONE or clicked(case.request) is not None
        if needs_looks and not case.looks:
            raise ValueError(f"{path}: {case.record.decision_id} has no frames")
    return cases


# --- the command -----------------------------------------------------------------------------


def report(verdicts: Sequence[Verdict]) -> str:
    lines: list[str] = []
    for verdict in verdicts:
        record = verdict.record
        lines.append(f"{record.decision_id}  {verdict.outcome.value}  run {record.snapshot.run_id}")
        lines.append(f"  Claude: {verdict.claude} - {record.decision}")
        lines.append(f"  agent:  {verdict.agent}")
        if verdict.why:
            lines.append(f"  why:    {verdict.why}")
    counts = {outcome: sum(v.outcome is outcome for v in verdicts) for outcome in Outcome}
    lines.append(", ".join(f"{outcome.value}: {n}" for outcome, n in counts.items() if n))
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_workbench.replay",
        description="Replay Claude's decisions through the rule agent and compare them.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--from",
        dest="first",
        type=datetime.date.fromisoformat,
        help="first day, YYYY-MM-DD",
    )
    source.add_argument("--sample", type=Path, help="replay a file written by --save-sample")
    parser.add_argument(
        "--to",
        dest="last",
        type=datetime.date.fromisoformat,
        help="last day (default: the first day)",
    )
    parser.add_argument("--run", metavar="RUN_ID", help="only this run of the workbench")
    parser.add_argument("--save-sample", type=Path, help="write the cases, without pictures")
    parser.add_argument("--data-root", type=Path, help=f"default: ${DATA_ROOT_ENV}")
    parser.add_argument("--manifest", type=Path, default=Path(MANIFEST_PATH))
    return parser


def _cases(
    args: argparse.Namespace, load_detector: Callable[[Path, Path], NodeDetector]
) -> list[Case]:
    sample: Path | None = args.sample
    if sample is not None:
        return [
            case for case in read_sample(sample) if args.run in (None, case.record.snapshot.run_id)
        ]
    data_root: Path | None = args.data_root or (
        Path(os.environ[DATA_ROOT_ENV]) if os.environ.get(DATA_ROOT_ENV) else None
    )
    if data_root is None:
        raise ReplayError(f"{DATA_ROOT_ENV} is not set and --data-root was not given")
    detector = load_detector(data_root, args.manifest)
    return load_cases(data_root, args.first, args.last or args.first, detector, run_id=args.run)


def _load_detector(data_root: Path, manifest: Path) -> NodeDetector:
    factory, why = node_detector(data_root, manifest)
    if factory is None:
        raise ReplayError(why)
    return factory()


def main(
    argv: Sequence[str] | None = None,
    load_detector: Callable[[Path, Path], NodeDetector] = _load_detector,
) -> int:
    args = _parser().parse_args(argv)
    try:
        cases = _cases(args, load_detector)
        if args.save_sample is not None:
            write_sample(args.save_sample, cases)
    except (ReplayError, ValueError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    verdicts = [replay(case) for case in cases]
    print(report(verdicts))
    if all(v.outcome is Outcome.SKIPPED for v in verdicts):
        print("error: nothing to compare", file=sys.stderr)
        return 2
    return 1 if any(v.outcome in FAILURES for v in verdicts) else 0


if __name__ == "__main__":
    sys.exit(main())
