"""What the counterattack rules would have done, next to what the player did (Issue #139).

    uv run python -m agl_workbench.fight_report --from 2026-12-26 [--to 2026-12-27] [--run RUN_ID]
    uv run python -m agl_workbench.fight_report --recording i106/s24-22 [--files 110-240]
        [--standing confirmed|candidate|unknown] [--map-not-allowed] [--save FILE]

Both print one table row per fight, and with `--details` every record. The first form reads the
files the workbench's shadow mode writes; the second runs the rules over a recording, where nobody
knows what the target is or which map it was, so both are said on the command line.

A recording does not answer to what the rules decide: the monster loses health because the player
struck it, not because the rules would have. So the table shows when they would strike and stop, not
how the fight would have gone.

Columns:

- **rules**: how often they would have pressed Q and the space bar;
- **player**: how often a skill was used (energy fell), and how often the target lost health,
  burning included (the bars do not tell them apart);
- **first strike**: when each struck first, in seconds after the fight was seen;
- **player idle**: the longest time the rules went on striking while the player did nothing;
- **stopped**: which rule stopped, and when;
- **wrong**: attacks that break the conditions, checked here once more from the records alone: the
  target confirmed and shown, in a fight, own health known and high enough, not after a stop.

Exit status: 0 when no attack is wrong, 1 when one is, 2 when there is nothing to read.
"""

import argparse
import csv
import datetime
import os
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from agl_agent.policy import FightParams, TargetVerdict
from agl_agent.state import load_frame
from agl_agent.state.combat import CombatWatcher
from agl_contracts import (
    FightAct,
    FightActKind,
    FightDecision,
    FightKey,
    Gauge,
    HudReading,
    Situation,
    TargetStanding,
    Timestamp,
    dump_record,
    iter_jsonl,
)
from agl_contracts.assets import DATA_ROOT_ENV
from agl_io.capture import Frame
from agl_workbench.fight_shadow import FightRecord, FightShadow, path_for

FRAMES_INDEX: Final = "frames.csv"


@dataclass(slots=True)
class Fight:
    """The records of one fight, in the order they were written."""

    run_id: str
    number: int
    decisions: list[FightDecision] = field(default_factory=list[FightDecision])
    acts: list[FightAct] = field(default_factory=list[FightAct])

    @property
    def records(self) -> list[FightRecord]:
        return sorted((*self.acts, *self.decisions), key=_at_ns)

    @property
    def start_ns(self) -> int:
        return _at_ns(self.records[0])

    @property
    def attacks(self) -> list[FightDecision]:
        return [d for d in self.decisions if d.key is not None]

    @property
    def stop(self) -> FightDecision | None:
        return next((d for d in self.decisions if d.stops), None)

    @property
    def targets(self) -> list[str]:
        """The targets the rules had something to say about, in order."""
        seen = (_target_text(d) for d in self.decisions if d.reading.target is not None)
        return list(dict.fromkeys(text for text in seen if text is not None))

    def wrong_attacks(self, params: FightParams) -> list[FightDecision]:
        stop = self.stop
        return [
            attack
            for attack in self.attacks
            if attack.standing is not TargetStanding.CONFIRMED
            or attack.reading.situation is not Situation.FIGHTING
            or not _healthy(attack.reading.hp, params.min_health)
            or (stop is not None and _at_ns(attack) >= _at_ns(stop))
        ]

    def idle_s(self) -> float | None:
        """The longest run of attacks without anything the player did in between."""
        if not self.attacks:
            return None
        longest = 0
        since: int | None = None
        for record in self.records:
            if isinstance(record, FightAct):
                since = None
            elif record.key is not None:
                since = _at_ns(record) if since is None else since
                longest = max(longest, _at_ns(record) - since)
        return longest / 1e9

    def after(self, record: FightRecord) -> float:
        """Seconds from the start of the fight to the record."""
        return (_at_ns(record) - self.start_ns) / 1e9


def _at_ns(record: FightRecord) -> int:
    return record.reading.ts.monotonic_ns


def _healthy(hp: Gauge | None, least: float) -> bool:
    return (
        hp is not None
        and hp.current is not None
        and bool(hp.maximum)
        and (hp.current / hp.maximum >= least)
    )


def _target_text(decision: FightDecision) -> str | None:
    target = decision.reading.target
    if target is None or target.hp.maximum is None:
        return None
    if decision.target_name is not None:
        return decision.target_name
    level = "?" if target.level is None else str(target.level)
    return f"{target.hp.maximum} hp (level {level})"


def fights(records: Iterable[FightRecord]) -> list[Fight]:
    """Sort the records into fights, in the order they began."""
    found: dict[tuple[str, int], Fight] = {}
    for record in records:
        fight = found.setdefault((record.run_id, record.fight), Fight(record.run_id, record.fight))
        if isinstance(record, FightDecision):
            fight.decisions.append(record)
        else:
            fight.acts.append(record)
    return list(found.values())


# --- where the records come from -------------------------------------------------------------


def read_log(
    directory: Path, first: datetime.date, last: datetime.date, run_id: str | None = None
) -> list[FightRecord]:
    """What the shadow mode wrote from `first` to `last`. A day without a file is empty; a line
    that cannot be read raises `ValueError` with its place."""
    records: list[FightRecord] = []
    day = first
    while day <= last:
        path = path_for(directory, day)
        if path.exists():
            records.extend(
                record
                for record in iter_jsonl(path)
                if isinstance(record, FightDecision | FightAct) and run_id in (None, record.run_id)
            )
        day += datetime.timedelta(days=1)
    return records


def replay(
    recordings: Path,
    segment: str,
    *,
    files: tuple[int, int] | None = None,
    standing: TargetStanding = TargetStanding.CONFIRMED,
    map_allowed: bool = True,
    params: FightParams | None = None,
) -> Iterator[FightRecord]:
    """Run the fast look and the rules over a recording's frames, at the times they were captured.
    Frame ids are the files' numbers in `frames.csv`, counted from 1."""
    directory = recordings / segment
    with (directory / FRAMES_INDEX).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    first, last = files or (1, len(rows))
    run_id = segment.replace("/", "-")
    watcher = CombatWatcher(run_id)

    def target(_frame: Frame | None, _reading: HudReading) -> TargetVerdict:
        return TargetVerdict(standing)

    shadow = FightShadow(run_id, target=target, map_allowed=lambda: map_allowed, params=params)
    for number, row in enumerate(rows[first - 1 : last], start=first):
        frame = load_frame(directory / row["file"], number)
        captured = Timestamp(
            monotonic_ns=int(row["monotonic_ns"]), session_ns=int(row["session_ns"])
        )
        # The older recordings give the local time without its offset.
        wall = datetime.datetime.fromisoformat(row["captured_local"]).astimezone()
        reading = watcher.look(frame, wall, captured).reading
        yield from shadow.step(frame, reading, wall)


# --- the table -------------------------------------------------------------------------------

HEADER: Final = (
    "fight",
    "began",
    "target",
    "rules: Q + space",
    "player: skills, target hurt",
    "first strike: rules / player",
    "player idle",
    "stopped",
    "wrong",
)


def table(found: Sequence[Fight], params: FightParams) -> str:
    """One Markdown row per fight."""
    rows = [HEADER, ("---",) * len(HEADER), *(_row(fight, params) for fight in found)]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _row(fight: Fight, params: FightParams) -> tuple[str, ...]:
    keys = Counter(attack.key for attack in fight.attacks)
    kinds = Counter(act.kind for act in fight.acts)
    first_attack = next(iter(fight.attacks), None)
    first_act = min(fight.acts, key=_at_ns, default=None)
    stop, idle = fight.stop, fight.idle_s()
    first = fight.records[0]
    return (
        f"{fight.run_id} #{fight.number}",
        f"{first.captured_at:%m-%d %H:%M:%S} (frame {first.reading.frame.frame_id})",
        ", ".join(fight.targets) or "-",
        f"{keys[FightKey.SKILL_Q]} + {keys[FightKey.SPACE]}",
        f"{kinds[FightActKind.SKILL]}, {kinds[FightActKind.TARGET_HURT]}",
        f"{_seconds(fight, first_attack)} / {_seconds(fight, first_act)}",
        "-" if idle is None else f"{idle:.1f} s",
        "-" if stop is None else f"{stop.rule} {_seconds(fight, stop)}",
        str(len(fight.wrong_attacks(params))),
    )


def _seconds(fight: Fight, record: FightRecord | None) -> str:
    return "-" if record is None else f"+{fight.after(record):.1f} s"


def details(fight: Fight) -> str:
    """Every record of the fight, one a line."""
    lines = [f"{fight.run_id} #{fight.number}"]
    for record in fight.records:
        reading = record.reading
        if isinstance(record, FightDecision):
            what = record.reason
        else:
            what = f"player: {record.kind.value} ({record.amount})"
        lines.append(f"  {fight.after(record):+7.2f} s  frame {reading.frame.frame_id:<7} {what}")
    return "\n".join(lines)


# --- the command -----------------------------------------------------------------------------


def _files(text: str) -> tuple[int, int]:
    first, dash, last = text.partition("-")
    if not dash or not first.isdigit() or not last.isdigit() or not 1 <= int(first) <= int(last):
        raise argparse.ArgumentTypeError("write FIRST-LAST, e.g. 110-240")
    return int(first), int(last)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_workbench.fight_report",
        description="What the counterattack rules would have done, next to what the player did.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--from",
        dest="first",
        type=datetime.date.fromisoformat,
        help="first day of the shadow mode's records, YYYY-MM-DD",
    )
    source.add_argument("--recording", help="run the rules over a recording, e.g. i106/s24-22")
    parser.add_argument(
        "--to",
        dest="last",
        type=datetime.date.fromisoformat,
        help="last day (default: the first day)",
    )
    parser.add_argument("--run", metavar="RUN_ID", help="only this run of the workbench")
    parser.add_argument("--files", type=_files, help="only these files of the recording")
    parser.add_argument(
        "--standing",
        type=TargetStanding,
        choices=list(TargetStanding),
        default=TargetStanding.CONFIRMED,
        help="what the archive would say about every target of the recording (default: confirmed)",
    )
    parser.add_argument(
        "--map-not-allowed",
        action="store_true",
        help="replay as if fighting back were not allowed on this map",
    )
    parser.add_argument("--details", action="store_true", help="print every record as well")
    parser.add_argument("--save", type=Path, help="write the records of the recording to a file")
    parser.add_argument("--data-root", type=Path, help=f"default: ${DATA_ROOT_ENV}")
    return parser


def _records(args: argparse.Namespace, data_root: Path) -> list[FightRecord]:
    if args.recording is None:
        return read_log(data_root / "fights", args.first, args.last or args.first, args.run)
    records = list(
        replay(
            data_root / "recordings",
            args.recording,
            files=args.files,
            standing=args.standing,
            map_allowed=not args.map_not_allowed,
        )
    )
    save: Path | None = args.save
    if save is not None:
        save.write_text(
            "".join(dump_record(r) + "\n" for r in records), encoding="utf-8", newline="\n"
        )
    return records


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root: str | None = args.data_root or os.environ.get(DATA_ROOT_ENV)
    if root is None:
        print(f"error: {DATA_ROOT_ENV} is not set and --data-root was not given", file=sys.stderr)
        return 2
    try:
        found = fights(_records(args, Path(root)))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if not found:
        print("error: there is no fight in it", file=sys.stderr)
        return 2
    params = FightParams()
    print(table(found, params))
    if args.details:
        for fight in found:
            print()
            print(details(fight))
    return 1 if any(fight.wrong_attacks(params) for fight in found) else 0


if __name__ == "__main__":
    sys.exit(main())
