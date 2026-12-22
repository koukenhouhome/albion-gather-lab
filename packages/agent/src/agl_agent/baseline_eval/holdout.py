"""Evaluate tin_ore_v2 on a labelled holdout test set (Issue #64).

Pure Python, like `audit`: CI tests it without the `detect` dependency group. A holdout test set
has no old report to compare with, so this module only checks that the dataset is one, and
formats what the run measured.

Layout of a labelled holdout set (`docs/datasets/tin_ore_holdout_v2.md`): every image directly in
`images/`, one YOLO label file per image in `labels/` (an empty file means "no tin ore", a
negative sample), and a `data.yaml` whose `val:` is `images`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from agl_agent.baseline_eval.audit import AuditImage, count_matches, label_path_for
from agl_agent.baseline_eval.reference import ALL, METRIC_NAMES, BoxMetrics
from agl_contracts.assets import DatasetAsset, DatasetPurpose, Manifest

IMAGE_DIR = "images"
LOSSY_SUFFIXES = frozenset({".jpg", ".jpeg"})
_IMAGE_SUFFIXES = frozenset({".png"}) | LOSSY_SUFFIXES


class HoldoutDatasetError(ValueError):
    """The dataset is not a labelled holdout test set this command can evaluate."""


def holdout_asset(manifest: Manifest, asset_id: str) -> DatasetAsset:
    """The manifest entry of `asset_id`, which must be a dataset with purpose holdout_test."""
    try:
        asset = manifest.get(asset_id)
    except KeyError:
        raise HoldoutDatasetError(f"{asset_id} is not in the asset manifest") from None
    if not isinstance(asset, DatasetAsset):
        raise HoldoutDatasetError(f"{asset_id} is a {asset.kind}, not a dataset")
    if asset.purpose is not DatasetPurpose.HOLDOUT_TEST:
        raise HoldoutDatasetError(
            f"{asset_id} has purpose {asset.purpose}, not {DatasetPurpose.HOLDOUT_TEST}; "
            "omit --dataset to evaluate the old validation split"
        )
    return asset


def holdout_images(dataset: Path) -> list[Path]:
    """The images of a labelled holdout set, checked against its layout; sorted by name.

    Refuses a set without `data.yaml` (`val: images`) or with an image that has no label file:
    an unlabelled image must not count as a negative sample.
    """
    data_yaml = dataset / "data.yaml"
    if not data_yaml.is_file():
        raise HoldoutDatasetError(f"{dataset} has no data.yaml; is it labelled?")
    val = _yaml_value(data_yaml.read_text(encoding="utf-8"), "val")
    if val != IMAGE_DIR:
        raise HoldoutDatasetError(f"{data_yaml}: expected 'val: {IMAGE_DIR}', got {val!r}")
    image_dir = dataset / IMAGE_DIR
    if not image_dir.is_dir():
        raise HoldoutDatasetError(f"{image_dir} does not exist")
    images = sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
    )
    if not images:
        raise HoldoutDatasetError(f"{image_dir} has no images")
    unlabelled = [p.name for p in images if not label_path_for(p).is_file()]
    if unlabelled:
        raise HoldoutDatasetError(
            f"{len(unlabelled)} image(s) have no label file, e.g. {unlabelled[0]}"
        )
    return images


def _yaml_value(text: str, key: str) -> str | None:
    """The value of a top-level `key: value` line; enough for data.yaml, no YAML dependency."""
    for line in text.splitlines():
        if line.startswith(f"{key}:"):
            value = line.split(":", 1)[1].split("#", 1)[0].strip()
            return value.strip("'\"")
    return None


def format_holdout_metrics(metrics: Mapping[str, BoxMetrics], names: Mapping[int, str]) -> str:
    """Ultralytics `val` metrics per class (in class id order) and overall.

    Ultralytics reports no row for a class without instances in the set; it shows as such.
    """
    lines = [
        "Holdout metrics (no old report to compare with)",
        f"{'class':<24}" + "".join(f"{m:>10}" for m in METRIC_NAMES),
    ]
    for name in [names[i] for i in sorted(names)] + [ALL]:
        row = metrics.get(name)
        if row is None:
            lines.append(f"{name:<24}{'no instances in this set':>40}")
        else:
            lines.append(f"{name:<24}" + "".join(f"{v:>10.3f}" for v in row.as_tuple()))
    return "\n".join(lines)


def format_dataset_summary(images: Sequence[AuditImage], names: Mapping[int, str]) -> str:
    """Image, box, negative and lossy-image counts of the labelled set."""
    boxes = {class_id: 0 for class_id in names}
    for image in images:
        for box in image.truth:
            boxes[box.class_id] = boxes.get(box.class_id, 0) + 1
    negatives = sum(1 for image in images if not image.truth)
    lossy = sum(1 for image in images if is_lossy(image.name))
    per_class = ", ".join(f"{names.get(c, str(c))} {n}" for c, n in sorted(boxes.items()))
    return (
        f"{len(images)} images, {sum(boxes.values())} boxes ({per_class}), "
        f"{negatives} negative (no box), {lossy} lossy JPEG"
    )


def is_lossy(name: str) -> bool:
    return Path(name).suffix.lower() in LOSSY_SUFFIXES


def format_negative_audit(images: Sequence[AuditImage], thresholds: Sequence[float]) -> str:
    """False positives on the negative images (no box), per confidence threshold."""
    negatives = [image for image in images if not image.truth]
    lines = [f"False positives on the {len(negatives)} negative image(s)"]
    for threshold in thresholds:
        fp = sum(
            c.fp
            for image in negatives
            for c in count_matches(image.truth, image.predictions, threshold).values()
        )
        lines.append(f"{threshold:>6.2f}  FP {fp}")
    return "\n".join(lines)


def format_image_audit(
    images: Sequence[AuditImage], thresholds: Sequence[float], names: Mapping[int, str]
) -> str:
    """TP, FP and FN of each given image per threshold and class (e.g. the lossy JPEG frames)."""
    lines = [f"{'conf':>6}  {'class':<24}{'TP':>4}{'FP':>4}{'FN':>4}"]
    for image in images:
        lines.append(image.name)
        for threshold in thresholds:
            counts = count_matches(image.truth, image.predictions, threshold)
            for class_id in sorted(names):
                c = counts.get(class_id)
                tp, fp, fn = (c.tp, c.fp, c.fn) if c is not None else (0, 0, 0)
                lines.append(f"{threshold:>6.2f}  {names[class_id]:<24}{tp:>4}{fp:>4}{fn:>4}")
    return "\n".join(lines)
