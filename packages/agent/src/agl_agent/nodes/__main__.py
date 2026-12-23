"""Check the live node detection path against baseline_eval and time it (Issue #87).

    uv run --group detect python -m agl_agent.nodes [--dataset ID] [--runs 200] [--device 0]
        [--data-root DIR] [--manifest assets/manifest.toml] [--config-dir DIR]

Run from the repository root. Checks the model and a labelled holdout test set (default
tin_ore_holdout_v2) against the asset manifest, then:

1. Consistency (criterion 2): predicts every image twice with the same model, FP32 and a 0.01
   confidence floor: once the way baseline_eval's audit does (from the file path), once through
   the live path (pixels turned into a BGRA frame, as the capture delivers them, then
   `observe_frame`). Both go through the same fixed-threshold audit at 0.25 and 0.5; precision
   and recall per class must agree within 0.01.
2. Latency (criterion 3): `observe_frame` on full frames with the live settings (0.25 floor),
   FP32 and FP16, after a warm-up; prints median, p95 and maximum.

Exit codes: 0 when every row agrees within 0.01; 1 when one does not; 2 when it cannot run (no
data, assets differ from the manifest, Ultralytics not installed, no CUDA device, ...).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agl_agent.baseline_eval.audit import AuditImage, audit, format_audit
from agl_agent.baseline_eval.holdout import HoldoutDatasetError, holdout_asset, holdout_images
from agl_agent.baseline_eval.reference import AUDIT_THRESHOLDS
from agl_agent.baseline_eval.runner import (
    AUDIT_FLOOR,
    DetectGroupMissingError,
    configure_ultralytics,
    load_model,
    model_names,
    run_audit_predictions,
    ultralytics_version,
)
from agl_agent.nodes.compare import (
    TOLERANCE,
    LatencySummary,
    box_agreement,
    compare_audits,
    format_agreement,
    format_comparison,
    format_latency,
    predictions_of,
    summarise_latency,
)
from agl_agent.nodes.detector import DEFAULT_MIN_CONFIDENCE, NodeDetector, observe_frame
from agl_agent.nodes.ultralytics_detector import UltralyticsNodeDetector
from agl_contracts import ClientGeometry, FrameMeta, ScreenPoint, SessionClock
from agl_contracts.assets import (
    DATA_ROOT_ENV,
    MANIFEST_PATH,
    ManifestError,
    load_manifest,
    repository_root,
    verify_manifest,
)
from agl_io.capture import Frame

MODEL_ID = "tin_ore_v2"
DATASET_ID = "tin_ore_holdout_v2"
CONFIG_DIR_ENV = "YOLO_CONFIG_DIR"
WARMUP_RUNS = 10

EXIT_OK = 0
EXIT_DIFFERS = 1
EXIT_UNUSABLE = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_agent.nodes",
        description="Compare the live node detection path with baseline_eval and time it.",
    )
    parser.add_argument(
        "--dataset",
        metavar="ID",
        default=DATASET_ID,
        help=f"a manifest dataset with purpose holdout_test (default: {DATASET_ID})",
    )
    parser.add_argument(
        "--runs", type=int, default=200, help="timed runs per precision (default: 200)"
    )
    parser.add_argument("--device", default="0", help="Ultralytics device (default: 0, the GPU)")
    parser.add_argument("--data-root", type=Path, help=f"default: ${DATA_ROOT_ENV}")
    parser.add_argument("--manifest", type=Path, default=Path(MANIFEST_PATH))
    parser.add_argument(
        "--config-dir",
        type=Path,
        help=f"Ultralytics settings and fonts (default: ${CONFIG_DIR_ENV}, "
        f"else <data root>/cache/ultralytics; never AppData)",
    )
    return parser


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return EXIT_UNUSABLE


def load_frame(path: Path, frame_id: int, clock: SessionClock) -> Frame:
    """An image file as the capture would deliver it: read-only BGRA pixels of a client area."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"cannot read {path}")
    pixels = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA), dtype=np.uint8)
    pixels.flags.writeable = False
    height, width = pixels.shape[:2]
    meta = FrameMeta(
        frame_id=frame_id,
        ts=clock.stamp(),
        source="file",
        geometry=ClientGeometry(origin=ScreenPoint(x=0, y=0), width=width, height=height),
    )
    return Frame(meta=meta, pixels=pixels)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.runs < 1:
        return _error("--runs must be at least 1")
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
        holdout_asset(manifest, dataset_id)
        reports = verify_manifest(
            manifest, data_root, repository_root(manifest_path), [MODEL_ID, dataset_id]
        )
    except HoldoutDatasetError as exc:
        return _error(str(exc))
    except (OSError, ManifestError, KeyError) as exc:
        return _error(f"cannot check the assets: {exc}")
    failed = [r.asset_id for r in reports if not r.ok]
    if failed:
        return _error(f"{', '.join(failed)} differ from the manifest; run: npm run assets:verify")
    model_asset = manifest.get(MODEL_ID)
    weights = data_root / model_asset.path
    try:
        images = holdout_images(data_root / manifest.get(dataset_id).path)
    except (OSError, HoldoutDatasetError) as exc:
        return _error(f"cannot evaluate {dataset_id}: {exc}")

    config_dir: Path | None = args.config_dir
    if config_dir is None:
        value = os.environ.get(CONFIG_DIR_ENV)
        config_dir = Path(value) if value else data_root / "cache" / "ultralytics"
    try:
        ultralytics = configure_ultralytics(config_dir)
    except DetectGroupMissingError as exc:
        return _error(str(exc))
    except Exception as exc:  # e.g. the config dir is a file, or torch fails to load
        return _error(f"cannot set up Ultralytics: {type(exc).__name__}: {exc}")

    try:
        print(f"ultralytics {ultralytics_version(ultralytics)}, model {weights}")
        print(f"dataset {dataset_id}, {len(images)} images, device {args.device}")
        model = load_model(ultralytics, weights)

        def detector(floor: float, fp16: bool) -> UltralyticsNodeDetector:
            return UltralyticsNodeDetector(
                model,
                asset_id=MODEL_ID,
                sha256=model_asset.sha256,
                min_confidence=floor,
                fp16=fp16,
                device=args.device,
            )

        clock = SessionClock()
        frames = [load_frame(path, i, clock) for i, path in enumerate(images)]
        code = _consistency(model, images, frames, detector(AUDIT_FLOOR, False), args.device)
        print()
        for fp16 in (False, True):
            samples = _time(detector(DEFAULT_MIN_CONFIDENCE, fp16), frames, args.runs, clock)
            precision = "FP16" if fp16 else "FP32"
            label = f"observe_frame {precision}, floor {DEFAULT_MIN_CONFIDENCE}"
            print(format_latency(f"{label}, {WARMUP_RUNS} warm-up runs excluded", samples))
        return code
    except Exception as exc:  # any failure inside Ultralytics or torch means "cannot run", not 1
        return _error(f"run failed: {type(exc).__name__}: {exc}")


def _consistency(
    model: Any,
    images: Sequence[Path],
    frames: Sequence[Frame],
    live: NodeDetector,
    device: str,
) -> int:
    names = model_names(model)
    baseline = run_audit_predictions(model, images, device=device)
    clock = SessionClock()
    live_images = [
        AuditImage(
            base.name, base.truth, predictions_of(observe_frame(live, frame, clock), live.names)
        )
        for base, frame in zip(baseline, frames, strict=True)
    ]
    base_result = audit(baseline, AUDIT_THRESHOLDS, names)
    live_result = audit(live_images, AUDIT_THRESHOLDS, names)
    print()
    print(format_audit(live_result, names))
    rows = compare_audits(base_result, live_result, names)
    print()
    print(format_comparison(rows))
    print(format_agreement(box_agreement(baseline, live_images)))
    over = [f"{r.threshold:.2f} {r.name}" for r in rows if not r.within(TOLERANCE)]
    print()
    if over:
        print(f"DIFFERS  beyond {TOLERANCE} of baseline_eval: {', '.join(over)}")
        return EXIT_DIFFERS
    print(f"OK  live path within {TOLERANCE} of baseline_eval at every threshold and class")
    return EXIT_OK


def _time(
    detector: NodeDetector, frames: Sequence[Frame], runs: int, clock: SessionClock
) -> LatencySummary:
    for i in range(WARMUP_RUNS):
        observe_frame(detector, frames[i % len(frames)], clock)
    samples = [
        observe_frame(detector, frames[i % len(frames)], clock).inference_ms for i in range(runs)
    ]
    return summarise_latency(samples)


if __name__ == "__main__":
    raise SystemExit(main())
