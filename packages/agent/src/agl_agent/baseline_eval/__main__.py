"""Evaluate the V2 tin ore model on its old validation split (Issue #33) or a holdout set (#64).

    uv run --group detect python -m agl_agent.baseline_eval [--dataset ID] [--fp32] [--device 0]
        [--data-root DIR] [--manifest assets/manifest.toml] [--config-dir DIR]

Run from the repository root. Checks the model and dataset against the asset manifest first, then
prints Ultralytics `val` metrics per class and overall and the fixed-threshold audit (TP, FP, FN
at confidence 0.25 and 0.5).

Without --dataset it evaluates tin_ore_state_v2/val and compares with the old report. Exit codes:
0 when every metric is within 0.01 of the old report and the audit matches exactly; 1 when
something differs.

With --dataset it evaluates a labelled holdout test set: a manifest dataset with purpose
holdout_test (e.g. tin_ore_holdout_v2), every image. There is no old report, so it also prints
the false positives on negative images and the audit of each lossy JPEG frame, and exits 0.

Exit code 2 either way when it cannot run (no data, an unknown or non-holdout dataset, an
unlabelled set, assets differ from the manifest, Ultralytics not installed, or the evaluation
itself fails, e.g. no CUDA device).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agl_agent.baseline_eval.audit import AuditImage, audit, format_audit
from agl_agent.baseline_eval.holdout import (
    IMAGE_DIR,
    HoldoutDatasetError,
    format_dataset_summary,
    format_holdout_metrics,
    format_image_audit,
    format_negative_audit,
    holdout_asset,
    holdout_images,
    is_lossy,
)
from agl_agent.baseline_eval.reference import (
    AUDIT_THRESHOLDS,
    TOLERANCE,
    audit_mismatches,
    compare_metrics,
    format_metrics,
)
from agl_agent.baseline_eval.runner import (
    DetectGroupMissingError,
    configure_ultralytics,
    load_model,
    model_names,
    run_audit_predictions,
    run_val,
    ultralytics_version,
    val_images,
)
from agl_contracts.assets import (
    DATA_ROOT_ENV,
    MANIFEST_PATH,
    ManifestError,
    load_manifest,
    repository_root,
    verify_manifest,
)

MODEL_ID = "tin_ore_v2"
DATASET_ID = "tin_ore_state_v2"
CONFIG_DIR_ENV = "YOLO_CONFIG_DIR"

EXIT_OK = 0
EXIT_DIFFERS = 1
EXIT_UNUSABLE = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_agent.baseline_eval",
        description="Evaluate tin_ore_v2 on tin_ore_state_v2/val and compare with the old "
        "report, or on a labelled holdout test set.",
    )
    parser.add_argument(
        "--dataset",
        metavar="ID",
        help="a manifest dataset with purpose holdout_test, e.g. tin_ore_holdout_v2 "
        f"(default: {DATASET_ID}/val, compared with the old report)",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="validate in FP32; the old report used FP16 (AMP), so mAP50-95 differs by ~0.02",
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
    holdout_id: str | None = args.dataset
    try:
        manifest = load_manifest(manifest_path)
        if holdout_id is not None:
            holdout_asset(manifest, holdout_id)
        dataset_id = holdout_id or DATASET_ID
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
    weights = data_root / manifest.get(MODEL_ID).path
    dataset = data_root / manifest.get(dataset_id).path
    images: list[Path] = []
    if holdout_id is not None:
        try:
            images = holdout_images(dataset)
        except (OSError, HoldoutDatasetError) as exc:
            return _error(f"cannot evaluate {holdout_id}: {exc}")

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
        if holdout_id is not None:
            return _evaluate_holdout(
                ultralytics, weights, dataset, images, fp16=not args.fp32, device=args.device
            )
        return _evaluate(ultralytics, weights, dataset, fp16=not args.fp32, device=args.device)
    except Exception as exc:  # any failure inside Ultralytics or torch means "cannot run", not 1
        return _error(f"evaluation failed: {type(exc).__name__}: {exc}")


def _evaluate(ultralytics: Any, weights: Path, dataset: Path, *, fp16: bool, device: str) -> int:
    print(f"ultralytics {ultralytics_version(ultralytics)}, model {weights}")
    print(f"dataset {dataset} (val split), val precision {'FP16' if fp16 else 'FP32'}")
    model = load_model(ultralytics, weights)
    names = model_names(model)

    val = run_val(model, dataset / "data.yaml", fp16=fp16, device=device)
    rows = compare_metrics(val.metrics)
    print()
    print(format_metrics(rows))

    images = run_audit_predictions(model, val_images(dataset), device=device)
    result = audit(images, AUDIT_THRESHOLDS, names)
    print()
    print(format_audit(result, names))
    mismatches = audit_mismatches(result, names)

    over = [r.name for r in rows if not r.within(TOLERANCE)]
    print()
    if over:
        print(f"DIFFERS  metrics beyond {TOLERANCE} of the old report: {', '.join(over)}")
    for line in mismatches:
        print(f"DIFFERS  audit {line}")
    if over or mismatches:
        return EXIT_DIFFERS
    print(f"OK  all metrics within {TOLERANCE} of the old report; audit matches")
    return EXIT_OK


def _evaluate_holdout(
    ultralytics: Any, weights: Path, dataset: Path, images: list[Path], *, fp16: bool, device: str
) -> int:
    print(f"ultralytics {ultralytics_version(ultralytics)}, model {weights}")
    print(
        f"dataset {dataset} (holdout test set, all {len(images)} images), "
        f"val precision {'FP16' if fp16 else 'FP32'}"
    )
    model = load_model(ultralytics, weights)
    names = model_names(model)

    val = run_val(model, dataset / "data.yaml", fp16=fp16, device=device, image_dir=IMAGE_DIR)
    print()
    print(format_holdout_metrics(val.metrics, names))

    predicted: list[AuditImage] = run_audit_predictions(model, images, device=device)
    print()
    print(format_dataset_summary(predicted, names))
    print()
    print(format_audit(audit(predicted, AUDIT_THRESHOLDS, names), names))
    print()
    print(format_negative_audit(predicted, AUDIT_THRESHOLDS))
    lossy = [image for image in predicted if is_lossy(image.name)]
    if lossy:
        print()
        print("Lossy JPEG frames (included in every number above)")
        print(format_image_audit(lossy, AUDIT_THRESHOLDS, names))
    print()
    print(f"OK  evaluated {len(images)} images of a holdout test set")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
