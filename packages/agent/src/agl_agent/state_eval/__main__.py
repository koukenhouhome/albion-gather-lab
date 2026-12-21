"""Evaluate the screen-state tree per state on the labelled holdout sets (Issue #46).

    uv run python -m agl_agent.state_eval [--dataset ID ...] [--data-root DIR]
        [--manifest assets/manifest.toml]

Run from the repository root. Checks each dataset against the asset manifest (it must be a
holdout test set), reads its `labels.csv` (format: `agl_agent.state_eval.labels`), runs the tree
on every frame and prints, per state judged from the picture: samples, sessions, visits, right,
unknown, wrong, accuracy and its Wilson 95% interval; then every frame not judged as labelled.

Exit codes: 0 when every state meets ADR 0001 criterion 3 (at least 20 samples from 2 sessions
and 4 visits, accuracy at least 95%, unknown counted as wrong); 1 when a state falls short;
2 when it cannot run (no data, assets differ from the manifest, not a holdout set, labels
missing or malformed, counted frames breaking the sampling rule, a frame that cannot be read).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from agl_agent.state import GAME_TREE, VISIBLE
from agl_agent.state_eval.classify import classify_frame, load_frame, prediction
from agl_agent.state_eval.labels import (
    LabeledFrame,
    LabelError,
    leaf_paths,
    load_labels,
    sampling_problems,
)
from agl_agent.state_eval.report import (
    Criteria,
    Outcome,
    format_misjudged,
    format_scores,
    score,
    targets,
)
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

# state_obs_holdout_v2 was merged into the tune set after its one evaluation (#60, decision 2);
# state_obs_holdout_v3 covers every state from sessions s11-s16 (#60, decision 3).
DEFAULT_DATASETS: Final = ("state_obs_holdout_v1", "state_obs_holdout_v3")

EXIT_OK: Final = 0
EXIT_FALLS_SHORT: Final = 1
EXIT_UNUSABLE: Final = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_agent.state_eval",
        description="Score the screen-state tree per state on labelled holdout frames.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        metavar="ID",
        help=f"holdout dataset id, repeatable (default: {', '.join(DEFAULT_DATASETS)})",
    )
    parser.add_argument("--data-root", type=Path, help=f"default: ${DATA_ROOT_ENV}")
    parser.add_argument("--manifest", type=Path, default=Path(MANIFEST_PATH))
    return parser


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return EXIT_UNUSABLE


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    datasets: list[str] = args.datasets or list(DEFAULT_DATASETS)
    data_root: Path | None = args.data_root
    if data_root is None:
        value = os.environ.get(DATA_ROOT_ENV)
        if not value:
            return _error(f"{DATA_ROOT_ENV} is not set; set it or pass --data-root")
        data_root = Path(value)
    if not data_root.is_dir():
        return _error(f"data directory {data_root} does not exist")

    manifest_path: Path = args.manifest
    try:
        manifest = load_manifest(manifest_path)
        assets = [manifest.get(dataset) for dataset in datasets]
        reports = verify_manifest(manifest, data_root, repository_root(manifest_path), datasets)
    except (OSError, ManifestError, KeyError) as exc:
        return _error(f"cannot check the assets: {exc}")
    for asset in assets:
        if not isinstance(asset, DatasetAsset) or asset.purpose is not DatasetPurpose.HOLDOUT_TEST:
            return _error(f"{asset.id} is not a holdout test set; only those are evaluated")
    failed = [r.asset_id for r in reports if not r.ok]
    if failed:
        return _error(f"{', '.join(failed)} differ from the manifest; run: npm run assets:verify")

    visible = next(state for state in GAME_TREE.root.states if state.name == VISIBLE)
    assert visible.below is not None
    screen = visible.below
    frames: list[LabeledFrame] = []
    try:
        for asset in assets:
            frames.extend(load_labels(asset.id, data_root / asset.path, leaf_paths(screen)))
    except LabelError as exc:
        return _error(f"bad labels:\n{exc}")
    broken = sampling_problems(frames)
    if broken:
        return _error("counted frames break the sampling rule:\n" + "\n".join(broken))

    outcomes: list[Outcome] = []
    for frame in frames:
        path = data_root / manifest.get(frame.dataset).path / frame.file
        try:
            picture = load_frame(path, frame.frame_id)
        except (OSError, ValueError) as exc:
            return _error(str(exc))
        outcomes.append(Outcome(frame=frame, prediction=prediction(classify_frame(picture))))
    return _report(datasets, outcomes)


def _report(datasets: Sequence[str], outcomes: Sequence[Outcome]) -> int:
    counted = sum(o.frame.counted for o in outcomes)
    criteria = Criteria()
    visible = next(state for state in GAME_TREE.root.states if state.name == VISIBLE)
    assert visible.below is not None
    scores = [score(target, outcomes, criteria) for target in targets(visible.below)]
    print(f"datasets {', '.join(datasets)}; state tree version {GAME_TREE.version}")
    print(f"{len(outcomes)} frames, {counted} counted, {len(outcomes) - counted} not counted")
    print()
    print(format_scores(scores))
    print()
    print("frames not judged as labelled:")
    print(format_misjudged(outcomes))
    short = [s.target.state for s in scores if not s.ok]
    print()
    if short:
        print(f"FALLS SHORT  {', '.join(short)}")
        return EXIT_FALLS_SHORT
    print(
        f"OK  every state: >= {criteria.min_samples} samples, >= {criteria.min_sessions} sessions,"
        f" >= {criteria.min_visits} visits, accuracy >= {criteria.min_accuracy:.0%}"
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
