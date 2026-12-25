"""Label recordings of fights and evaluate the health bar reading on them, once (Issue #142).

    uv run python -m agl_agent.combat_eval build DIR        # clips.csv -> clips, empty label files
    uv run python -m agl_agent.combat_eval sheets DIR ...   # pictures to label from
    uv run python -m agl_agent.combat_eval pick DIR         # situations.csv -> figures.csv to fill
    uv run python -m agl_agent.combat_eval check DIR        # the labels, and what is still missing
    uv run python -m agl_agent.combat_eval rehearse DIR     # score a set that is NOT a holdout set
    uv run python -m agl_agent.combat_eval run ID           # evaluate a holdout set, once

Run from the repository root. Steps and rules: docs/datasets/combat_holdout.md. Only `rehearse`
and `run` run the judged code. `run` takes a dataset of the asset manifest whose purpose is
holdout_test, wants everything committed, and writes a record before it judges a frame; with a
record already there it refuses, unless `--again REASON` says why, which goes into the record.

Exit codes: 0 done, and for `check`, `rehearse` and `run` everything required is there or met;
1 something required is missing or falls short; 2 it cannot run.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from agl_agent.combat_eval.labels import (
    FIGURES_FILE,
    CombatLabels,
    all_picks,
    coverage,
    load_clips,
    load_labels,
    load_situations,
)
from agl_agent.combat_eval.ledger import (
    LedgerError,
    append,
    committed_code,
    entries,
    ledger_path,
    now,
)
from agl_agent.combat_eval.replay import replay
from agl_agent.combat_eval.score import Criteria, Score, format_score, score
from agl_agent.combat_eval.sheets import (
    big_hud_tile,
    build,
    draw_sheets,
    hud_tile,
    whole_tile,
    write_figures_template,
)
from agl_agent.node_done.labels import LabelError
from agl_agent.state.combat.tracker import DETECTOR, VERSION
from agl_contracts.assets import (
    DATA_ROOT_ENV,
    MANIFEST_PATH,
    DatasetAsset,
    DatasetPurpose,
    ManifestError,
    load_manifest,
    repository_root,
    verify_manifest,
)

EXIT_OK: Final = 0
EXIT_FALLS_SHORT: Final = 1
EXIT_UNUSABLE: Final = 2

RATE_NOTE: Final = (
    "The recordings hold 4 frames a second; the workbench looks about 20 times a second. So here\n"
    "a fight starts up to 0.25 s later (two looks with the glow), a new target's numbers are\n"
    "believed after 0.5 s instead of 0.1 s (three looks), hits less than 0.25 s apart are one\n"
    "event, and a red portrait can fall between two frames. This is not a test of the live rate."
)


class RefusedError(Exception):
    """The command cannot run; the message says why."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_agent.combat_eval",
        description="Label recordings of fights and evaluate the health bar reading on them.",
    )
    parser.add_argument("--data-root", type=Path, help=f"default: ${DATA_ROOT_ENV}")
    parser.add_argument("--manifest", type=Path, default=Path(MANIFEST_PATH))
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("build", "make the clips that clips.csv names"),
        ("sheets", "draw the pictures to label from"),
        ("pick", "write figures.csv with the frames to read, and their pictures"),
        ("check", "check the labels and list what is still missing"),
        ("rehearse", "score a set that is not a holdout set"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("directory", type=Path, metavar="DIR")
        if name == "sheets":
            command.add_argument("--clip", help="default: every clip")
            command.add_argument("--every", type=int, default=1, metavar="N", help="each Nth frame")
            command.add_argument("--first", type=int, help="first frame id")
            command.add_argument("--last", type=int, help="last frame id")
            command.add_argument("--whole", action="store_true", help="the whole picture, small")
        if name in ("sheets", "pick"):
            command.add_argument(
                "--out", type=Path, help="default: <data root>/staging/combat_labels/<DIR's name>"
            )
    run = commands.add_parser("run", help="evaluate a holdout set, once")
    run.add_argument("dataset", metavar="ID")
    run.add_argument("--again", metavar="REASON", help="run although it was evaluated before")
    return parser


def _data_root(args: argparse.Namespace) -> Path:
    given: Path | None = args.data_root
    value = os.environ.get(DATA_ROOT_ENV)
    if given is None and not value:
        raise RefusedError(f"{DATA_ROOT_ENV} is not set; set it or pass --data-root")
    root = given or Path(value or "")
    if not root.is_dir():
        raise RefusedError(f"data directory {root} does not exist")
    return root


def _sheets(args: argparse.Namespace, data_root: Path) -> int:
    directory: Path = args.directory
    if args.every < 1:
        raise RefusedError("--every must be at least 1")
    clips = load_clips(directory)
    if args.clip is not None and args.clip not in clips:
        raise RefusedError(f"{args.clip} is not a clip of {directory}")
    out: Path = args.out or data_root / "staging" / "combat_labels" / directory.resolve().name
    whole: bool = args.whole
    for name, clip in clips.items():
        if args.clip not in (None, name):
            continue
        frames = [
            frame
            for frame in clip.frames
            if (args.first is None or frame.frame_id >= args.first)
            and (args.last is None or frame.frame_id <= args.last)
        ][:: args.every]
        written = draw_sheets(
            directory,
            clip,
            frames,
            out,
            cut=whole_tile if whole else hud_tile,
            rows=5 if whole else 12,
            prefix="whole-" if whole else "",
        )
        print(f"{name}: {len(frames)} frames on {len(written)} sheets in {out}")
    return EXIT_OK


def _pick(args: argparse.Namespace, data_root: Path) -> int:
    directory: Path = args.directory
    clips, stays = load_situations(directory)
    chosen = all_picks(stays)
    if (directory / FIGURES_FILE).exists():
        raise RefusedError(f"{FIGURES_FILE} is already there; it is never written over")
    out: Path = args.out or data_root / "staging" / "combat_labels" / directory.resolve().name
    for name, clip in clips.items():
        frames = [pick.frame for pick in chosen if pick.stay.clip == name]
        draw_sheets(
            directory, clip, frames, out, cut=big_hud_tile, columns=1, rows=6, prefix="figures-"
        )
    write_figures_template(directory, chosen)
    print(f"{FIGURES_FILE}: {len(chosen)} frames to read; pictures in {out}")
    return EXIT_OK


def _coverage(labels: CombatLabels) -> bool:
    """Print what the set holds; whether it is enough."""
    rows = coverage(labels)
    for what, count, needed in rows:
        print(f"{'ok     ' if count >= needed else 'MISSING'}  {what}: {count} of {needed}")
    return all(count >= needed for _, count, needed in rows)


def _evaluate(directory: Path, labels: CombatLabels) -> tuple[Score, Score]:
    replayed = replay(directory, list(labels.clips.values()))
    return score(labels, replayed, changed=False), score(labels, replayed, changed=True)


def _report(first: Score, changed: Score) -> tuple[str, list[str]]:
    """The report, and what falls short."""
    short = first.shortfalls(Criteria())
    parts = [
        f"judged by {DETECTOR} version {VERSION}; an unknown is never right\n{RATE_NOTE}",
        format_score("FIRST AVATAR (counts towards the criteria)", first),
        format_score("OTHER AVATARS (reported only)", changed),
        f"FALLS SHORT  {'; '.join(short)}" if short else "OK  criteria 2 and 3 of #142 are met",
    ]
    return "\n\n".join(parts), short


def _rehearse(args: argparse.Namespace, data_root: Path) -> int:
    directory: Path = args.directory
    # A holdout set is labelled before it is registered, so "not registered as one" is not enough.
    training = {
        (data_root / asset.path).resolve()
        for asset in load_manifest(args.manifest).assets
        if isinstance(asset, DatasetAsset) and asset.purpose is DatasetPurpose.TRAINING
    }
    resolved = directory.resolve()
    if resolved.is_relative_to((data_root / "datasets").resolve()) and resolved not in training:
        raise RefusedError(
            f"{directory} is not registered as a training set, so it may be a holdout set, which is"
            " evaluated once, with `run`"
        )
    labels = load_labels(directory)
    print("REHEARSAL: this only shows that the tools work. It is not an independent result.")
    enough = _coverage(labels)
    print()
    report, short = _report(*_evaluate(directory, labels))
    print(report)
    return EXIT_FALLS_SHORT if short or not enough else EXIT_OK


def _run(args: argparse.Namespace, data_root: Path) -> int:
    dataset: str = args.dataset
    again: str | None = args.again
    manifest_path: Path = args.manifest
    repository = repository_root(manifest_path)
    manifest = load_manifest(manifest_path)
    try:
        asset = manifest.get(dataset)
    except KeyError:
        raise RefusedError(f"{dataset} is not in the asset manifest") from None
    if not isinstance(asset, DatasetAsset) or asset.purpose is not DatasetPurpose.HOLDOUT_TEST:
        raise RefusedError(f"{dataset} is not a holdout test set; only those are evaluated")
    ledger = ledger_path(data_root, dataset)
    before = entries(ledger)
    starts = [entry for entry in before if entry.get("event") == "started"]
    if before and not (again and again.strip()):
        raise RefusedError(f"{dataset} was evaluated before ({ledger}); it is evaluated once")
    commit = committed_code(repository)
    if not all(r.ok for r in verify_manifest(manifest, data_root, repository, [dataset])):
        raise RefusedError(f"{dataset} differs from the manifest; run: npm run assets:verify")
    directory = data_root / asset.path
    labels = load_labels(directory)
    if not _coverage(labels):
        print("\nNot evaluated: the set lacks what is marked MISSING. Its one run is still unused.")
        return EXIT_FALLS_SHORT
    number = len(starts) + 1
    started = now()
    entry: dict[str, object] = {
        "event": "started",
        "run": number,
        "dataset": dataset,
        "sha256": asset.sha256,
        "commit": commit,
        "detector": f"{DETECTOR} {VERSION}",
        "at": started,
    }
    append(ledger, entry | ({"again": again} if before else {}))
    head = f"{dataset} (sha256 {asset.sha256}), run {number}, {started}, commit {commit}"
    if before:
        head += f"\nNOT THE FIRST RUN, so not an independent result. Reason given: {again}"
    first, changed = _evaluate(directory, labels)
    report, short = _report(first, changed)
    # Saved before it is printed: the set is not judged again for the sake of its report.
    saved = ledger.with_name(f"{dataset}-run{number}.txt")
    saved.write_text(f"{head}\n{report}\n", encoding="utf-8", newline="\n")
    append(
        ledger,
        {
            "event": "finished",
            "run": number,
            "at": now(),
            "met": not short,
            "shortfalls": short,
            "report": saved.name,
            "first_avatar": first.summary(),
            "other_avatars": changed.summary(),
        },
    )
    print(f"\n{head}\n{report}\nrecorded in {ledger}, the report in {saved}")
    return EXIT_FALLS_SHORT if short else EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a Chinese path or reason must not end a run
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    try:
        data_root = _data_root(args)
        match args.command:
            case "build":
                print("\n".join(build(args.directory, data_root)))
                return EXIT_OK
            case "sheets":
                return _sheets(args, data_root)
            case "pick":
                return _pick(args, data_root)
            case "check":
                return EXIT_OK if _coverage(load_labels(args.directory)) else EXIT_FALLS_SHORT
            case "rehearse":
                return _rehearse(args, data_root)
            case _:
                return _run(args, data_root)
    except LabelError as exc:
        print(f"error: bad labels:\n{exc}", file=sys.stderr)
    except (RefusedError, LedgerError, ManifestError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
    return EXIT_UNUSABLE


if __name__ == "__main__":
    raise SystemExit(main())
