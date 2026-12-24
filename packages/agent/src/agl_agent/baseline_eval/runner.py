"""Run the V2 model's validation and audit predictions through Ultralytics (Issue #33).

Ultralytics is imported by `agl_agent.nodes.yolo` (the only module that does, #89); its objects
are treated as `Any` and converted to plain Python values right here.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agl_agent.baseline_eval.audit import (
    AuditImage,
    ImageBox,
    Prediction,
    label_cache_path,
    label_path_for,
)
from agl_agent.baseline_eval.audit import parse_yolo_labels as _parse_labels
from agl_agent.baseline_eval.reference import ALL, BoxMetrics
from agl_agent.nodes.yolo import (
    IMGSZ,
    MAX_DET,
    NMS_IOU,
    DetectGroupMissingError,
    configure_ultralytics,
    load_model,
    model_names,
    ultralytics_version,
)

__all__ = [
    "IMGSZ",
    "NMS_IOU",
    "DetectGroupMissingError",
    "configure_ultralytics",
    "load_model",
    "model_names",
    "ultralytics_version",
]

# Settings of the old V2 evaluation (model card `docs/models/tin_ore_v2.md`).
VAL_BATCH = 8  # Ultralytics validates at twice the training batch (4) during training.
AUDIT_FLOOR = 0.01  # The old audit predicted at 0.01, then applied each threshold.
AUDIT_MAX_DET = MAX_DET
VAL_IMAGE_DIR = "images/val"  # data.yaml `val:` of tin_ore_state_v2


@dataclass(frozen=True, slots=True)
class ValResult:
    names: Mapping[int, str]
    metrics: Mapping[str, BoxMetrics]  # class name -> metrics, plus ALL


def run_val(
    model: Any, data_yaml: Path, *, fp16: bool, device: str, image_dir: str = VAL_IMAGE_DIR
) -> ValResult:
    """Ultralytics `val` on the dataset's val split; run files go to a temporary directory.

    `image_dir` is the `val:` entry of data.yaml. Ultralytics keeps parsed labels in a cache next
    to the label directory (`labels/val.cache`, or `labels.cache` for `val: images`) and trusts
    it when file sizes and times match; the manifest does not cover that file (`ignore`), and a
    truncated one makes `val` fail. It is deleted first, so the labels are always read from the
    verified files.
    """
    names = model_names(model)
    label_cache_path(data_yaml.parent, image_dir).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="agl-val-") as runs:
        result: Any = model.val(
            data=str(data_yaml),
            split="val",
            imgsz=IMGSZ,
            batch=VAL_BATCH,
            iou=NMS_IOU,
            device=device,
            quantize=16 if fp16 else None,
            plots=False,
            save_json=False,
            project=runs,
            name="val",
            verbose=False,
        )
    box: Any = result.box
    metrics: dict[str, BoxMetrics] = {}
    class_index: Sequence[Any] = list(box.ap_class_index)
    for position, class_id in enumerate(class_index):
        p, r, ap50, ap = (float(v) for v in box.class_result(position))
        metrics[names[int(class_id)]] = BoxMetrics(p, r, ap50, ap)
    metrics[ALL] = BoxMetrics(float(box.mp), float(box.mr), float(box.map50), float(box.map))
    return ValResult(names=names, metrics=metrics)


def val_images(data_root: Path) -> list[Path]:
    """The val split images of a YOLO-layout dataset (data.yaml `val: images/val`)."""
    return sorted(p for p in (data_root / VAL_IMAGE_DIR).iterdir() if p.is_file())


def run_audit_predictions(model: Any, images: Sequence[Path], *, device: str) -> list[AuditImage]:
    """Predict every image once at the low floor; thresholds are applied by `audit.audit`.

    FP32, like the old audit script (it did not set half).
    """
    results: list[Any] = model.predict(
        source=[str(p) for p in images],
        imgsz=IMGSZ,
        conf=AUDIT_FLOOR,
        iou=NMS_IOU,
        max_det=AUDIT_MAX_DET,
        device=device,
        verbose=False,
        stream=False,
    )
    out: list[AuditImage] = []
    for image, result in zip(images, results, strict=True):
        height, width = (int(v) for v in result.orig_shape)
        label = label_path_for(image)
        text = label.read_text(encoding="utf-8") if label.exists() else ""
        truth = _parse_labels(text, width, height, source=str(label))
        boxes: Any = result.boxes
        predictions: list[Prediction] = []
        for c, conf, xyxy in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
        ):
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            predictions.append(Prediction(ImageBox(int(c), x1, y1, x2, y2), float(conf)))
        out.append(AuditImage(image.name, truth, predictions))
    return out
