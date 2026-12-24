"""Evaluate the node-done tracker on a node_done dataset (Issue #88, criterion 3).

    uv run --group detect python -m agl_agent.node_done --dataset ID [--device 0]
        [--data-root DIR] [--manifest assets/manifest.toml] [--config-dir DIR] [--no-cache]
        [--radius PX] [--confirm-s S] [--confirm-frames N]     # tune sets only

Run from the repository root. Checks the dataset and `tin_ore_v2` against the asset manifest,
reads the labels (docs/datasets/node_done.md), runs the state tree and the detector on every
frame (cached in <data root>/cache/node_done/), feeds each episode to a fresh tracker and prints
one line per episode, then the summary.

No dataset is the default: a holdout set is evaluated once, not by accident. It is evaluated with
the tracker's own defaults: the overrides are refused for it, so it cannot be used to tune them.

Exit codes: 0 when the results meet criterion 3 (at least 20 nodes used up from 2 sessions,
right at least 95%, no false positive with the panel hidden or the node not empty); 1 when they
fall short; 2 when it cannot run (no data, assets differ from the manifest, labels malformed,
Ultralytics not installed, ...).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

from agl_agent.node_done.labels import LabelError, load_labels
from agl_agent.node_done.observe import default_cache, observe_dataset
from agl_agent.node_done.score import (
    DEFAULT_TOLERANCE_S,
    Criteria,
    format_results,
    format_summary,
    run_all,
    summarise,
)
from agl_agent.node_done.tracker import NodeDoneParams
from agl_agent.nodes import NodeDetector
from agl_agent.state import GAME_TREE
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

MODEL_ID: Final = "tin_ore_v2"
CONFIG_DIR_ENV: Final = "YOLO_CONFIG_DIR"

EXIT_OK: Final = 0
EXIT_FALLS_SHORT: Final = 1
EXIT_UNUSABLE: Final = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_agent.node_done",
        description="Score the node-done tracker per labelled node.",
    )
    parser.add_argument(
        "--dataset",
        metavar="ID",
        required=True,
        help="a node_done dataset of the manifest (a holdout set only once)",
    )
    parser.add_argument("--device", default="0", help="Ultralytics device (default: 0, the GPU)")
    parser.add_argument("--data-root", type=Path, help=f"default: ${DATA_ROOT_ENV}")
    parser.add_argument("--manifest", type=Path, default=Path(MANIFEST_PATH))
    parser.add_argument(
        "--config-dir",
        type=Path,
        help=f"Ultralytics settings (default: ${CONFIG_DIR_ENV}, else <data root>/cache/"
        "ultralytics; never AppData)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="run the detector even if a cache exists"
    )
    parser.add_argument("--radius", type=float, help="tune sets only: radius_px")
    parser.add_argument("--confirm-s", type=float, help="tune sets only: confirm_s")
    parser.add_argument("--confirm-frames", type=int, help="tune sets only: confirm_frames")
    return parser


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return EXIT_UNUSABLE


def _params(args: argparse.Namespace, holdout: bool) -> NodeDoneParams | str:
    """The tracker's settings, or why they cannot be used."""
    overrides = {
        "radius_px": args.radius,
        "confirm_s": args.confirm_s,
        "confirm_frames": args.confirm_frames,
    }
    given = {k: v for k, v in overrides.items() if v is not None}
    if given and holdout:
        return "a holdout set is evaluated with the defaults only: it must not tune them"
    try:
        return replace(NodeDoneParams(), **given)
    except ValueError as exc:
        return str(exc)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    data_root: Path | None = args.data_root
    if data_root is None:
        value = os.environ.get(DATA_ROOT_ENV)
        if not value:
            return _error(f"{DATA_ROOT_ENV} is not set; set it or pass --data-root")
        data_root = Path(value)
    if not data_root.is_dir():
        return _error(f"data directory {data_root} does not exist")

    manifest_path: Path = args.manifest
    dataset_id: str = args.dataset
    try:
        manifest = load_manifest(manifest_path)
        asset = manifest.get(dataset_id)
        model = manifest.get(MODEL_ID)
        reports = verify_manifest(
            manifest, data_root, repository_root(manifest_path), [MODEL_ID, dataset_id]
        )
    except (OSError, ManifestError, KeyError) as exc:
        return _error(f"cannot check the assets: {exc}")
    if not isinstance(asset, DatasetAsset):
        return _error(f"{dataset_id} is not a dataset")
    failed = [r.asset_id for r in reports if not r.ok]
    if failed:
        return _error(f"{', '.join(failed)} differ from the manifest; run: npm run assets:verify")
    holdout = asset.purpose is DatasetPurpose.HOLDOUT_TEST
    params = _params(args, holdout)
    if isinstance(params, str):
        return _error(params)

    directory = data_root / asset.path
    try:
        labels = load_labels(directory)
    except LabelError as exc:
        return _error(f"bad labels:\n{exc}")

    config_dir: Path | None = args.config_dir
    if config_dir is None:
        value = os.environ.get(CONFIG_DIR_ENV)
        config_dir = Path(value) if value else data_root / "cache" / "ultralytics"
    weights = data_root / model.path

    def detector() -> NodeDetector:
        # Imported here: only this path needs the optional detect group (Issue #54).
        from agl_agent.nodes.ultralytics_detector import UltralyticsNodeDetector

        return UltralyticsNodeDetector.load(
            weights,
            config_dir=config_dir,
            asset_id=MODEL_ID,
            sha256=model.sha256,
            device=args.device,
        )

    cache = None
    if not args.no_cache:
        cache = default_cache(data_root, dataset_id, asset.sha256, MODEL_ID, model.sha256)
    try:
        observed = observe_dataset(directory, labels.clips.values(), detector, cache)
    except Exception as exc:  # Ultralytics, torch, a frame that cannot be read: cannot run
        return _error(f"cannot observe the frames: {type(exc).__name__}: {exc}")

    try:
        results = run_all(labels, observed, params, DEFAULT_TOLERANCE_S)
    except LabelError as exc:
        return _error(f"bad labels:\n{exc}")
    summary = summarise(results)
    purpose = "holdout test set" if holdout else "TUNE SET (not a holdout result)"
    print(f"dataset {dataset_id} ({purpose}); state tree version {GAME_TREE.version}")
    print(
        f"tracker: radius {params.radius_px:g} px around {params.player.x},{params.player.y},"
        f" confirm {params.confirm_s:g} s and {params.confirm_frames} frames;"
        f" tolerance {DEFAULT_TOLERANCE_S:g} s"
    )
    print(f"cache: {cache if cache is not None else 'off'}")
    print()
    print(format_results(results))
    print()
    print(format_summary(summary))
    criteria = Criteria()
    short = summary.shortfalls(criteria)
    print()
    if short:
        print(f"FALLS SHORT  {'; '.join(short)}")
        return EXIT_FALLS_SHORT
    print(
        f"OK  >= {criteria.min_done} nodes used up from >= {criteria.min_sessions} sessions,"
        f" right >= {criteria.min_accuracy:.0%}, no false positive with the panel hidden or the"
        " node not empty"
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
