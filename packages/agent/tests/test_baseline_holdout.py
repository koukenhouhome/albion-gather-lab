"""The holdout evaluation of V2 (Issue #64), without Ultralytics or local assets.

These run in CI; Ultralytics is replaced by fakes. The real run is recorded in the model card
`docs/models/tin_ore_v2.md`.
"""

from pathlib import Path

import pytest

import agl_agent.baseline_eval.__main__ as cli
from agl_agent.baseline_eval.audit import AuditImage, ImageBox, Prediction, label_cache_path
from agl_agent.baseline_eval.holdout import (
    HoldoutDatasetError,
    format_dataset_summary,
    format_holdout_metrics,
    format_image_audit,
    format_negative_audit,
    holdout_asset,
    holdout_images,
)
from agl_agent.baseline_eval.reference import ALL, BoxMetrics
from agl_agent.baseline_eval.runner import ValResult
from agl_contracts.assets import load_manifest

NAMES = {0: "ore_t3_tin_available", 1: "ore_t3_tin_after"}
DATA_YAML = "train: images\nval: images  # all frames\nnames:\n  0: a\n  1: b\n"

MANIFEST = """schema_version = 1

[[assets]]
id = "tin_ore_v2"
kind = "model"
description = "test"
path = "models/tin_ore_v2/best.pt"
size = 1
sha256 = "{sha}"
model_card = "docs/models/tin_ore_v2.md"
trained_on = ["train_set"]

[[assets]]
id = "train_set"
kind = "dataset"
description = "test"
purpose = "training"
path = "datasets/train_set"
files = 1
size = 1
sha256 = "{sha}"
file_list = "assets/datasets/train_set.files.tsv"

[[assets]]
id = "hold"
kind = "dataset"
description = "test"
purpose = "holdout_test"
path = "datasets/hold"
files = 1
size = 1
sha256 = "{sha}"
file_list = "assets/datasets/hold.files.tsv"
"""


def write_manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "repo" / "assets" / "manifest.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(MANIFEST.format(sha="0" * 64), encoding="utf-8")
    return manifest


def write_holdout(dataset: Path, labels: dict[str, str | None], data_yaml: str = DATA_YAML) -> None:
    """Images named by `labels`; a None label means the image has no label file."""
    (dataset / "images").mkdir(parents=True)
    (dataset / "labels").mkdir()
    (dataset / "data.yaml").write_text(data_yaml, encoding="utf-8")
    for name, text in labels.items():
        (dataset / "images" / name).write_bytes(b"not decoded here")
        if text is not None:
            (dataset / "labels" / name).with_suffix(".txt").write_text(text, encoding="utf-8")


def box(class_id: int, x: float) -> ImageBox:
    return ImageBox(class_id, x, 0, x + 10, 10)


def pred(class_id: int, x: float, conf: float) -> Prediction:
    return Prediction(box(class_id, x), conf)


# --- which datasets are accepted ------------------------------------------------------------


def test_only_holdout_datasets_of_the_manifest_are_accepted(tmp_path: Path) -> None:
    manifest = load_manifest(write_manifest(tmp_path))
    assert holdout_asset(manifest, "hold").id == "hold"
    with pytest.raises(HoldoutDatasetError, match="not in the asset manifest"):
        holdout_asset(manifest, "absent")
    with pytest.raises(HoldoutDatasetError, match="not a dataset"):
        holdout_asset(manifest, "tin_ore_v2")
    with pytest.raises(HoldoutDatasetError, match="purpose training"):
        holdout_asset(manifest, "train_set")


def test_holdout_images_are_sorted_and_include_jpeg(tmp_path: Path) -> None:
    write_holdout(tmp_path, {"b.jpg": "", "a.png": "0 0.5 0.5 0.1 0.1\n"})
    (tmp_path / "images" / "notes.txt").write_text("not an image", encoding="utf-8")
    assert [p.name for p in holdout_images(tmp_path)] == ["a.png", "b.jpg"]


def test_an_unlabelled_set_is_refused(tmp_path: Path) -> None:
    with pytest.raises(HoldoutDatasetError, match=r"no data\.yaml"):
        holdout_images(tmp_path)


def test_an_image_without_a_label_file_is_not_a_negative(tmp_path: Path) -> None:
    write_holdout(tmp_path, {"a.png": "", "b.png": None})
    with pytest.raises(
        HoldoutDatasetError, match=r"1 image\(s\) have no label file, e\.g\. b\.png"
    ):
        holdout_images(tmp_path)


def test_the_val_entry_must_be_the_flat_image_directory(tmp_path: Path) -> None:
    write_holdout(tmp_path, {"a.png": ""}, data_yaml="train: images/train\nval: 'images/val'\n")
    with pytest.raises(HoldoutDatasetError, match="got 'images/val'"):
        holdout_images(tmp_path)


def test_label_cache_sits_beside_the_label_directory() -> None:
    root = Path("data")
    assert label_cache_path(root, "images/val") == root / "labels" / "val.cache"
    assert label_cache_path(root, "images") == root / "labels.cache"


# --- what is reported -----------------------------------------------------------------------

IMAGES = [
    AuditImage("a.png", [box(0, 0), box(1, 50)], [pred(0, 0, 0.9), pred(1, 50, 0.3)]),
    AuditImage("neg.png", [], [pred(0, 200, 0.6), pred(1, 300, 0.3)]),
    AuditImage("lossy.JPG", [box(0, 0)], []),
]


def test_summary_counts_boxes_negatives_and_lossy_frames() -> None:
    assert format_dataset_summary(IMAGES, NAMES) == (
        "3 images, 3 boxes (ore_t3_tin_available 2, ore_t3_tin_after 1), "
        "1 negative (no box), 1 lossy JPEG"
    )


def test_false_positives_on_negative_images_per_threshold() -> None:
    lines = format_negative_audit(IMAGES, (0.25, 0.5)).splitlines()
    assert lines == ["False positives on the 1 negative image(s)", "  0.25  FP 2", "  0.50  FP 1"]


def test_image_audit_lists_every_class_at_every_threshold() -> None:
    lines = format_image_audit([IMAGES[2]], (0.25, 0.5), NAMES).splitlines()
    assert lines[1] == "lossy.JPG"
    assert len(lines) == 2 + 2 * 2
    assert lines[2].split() == ["0.25", "ore_t3_tin_available", "0", "0", "1"]
    assert lines[3].split() == ["0.25", "ore_t3_tin_after", "0", "0", "0"]


def test_a_class_without_instances_is_shown_as_such() -> None:
    metrics = {"ore_t3_tin_available": BoxMetrics(0.5, 0.25, 0.4, 0.2), ALL: BoxMetrics(1, 1, 1, 1)}
    lines = format_holdout_metrics(metrics, NAMES).splitlines()
    assert lines[2].split() == ["ore_t3_tin_available", "0.500", "0.250", "0.400", "0.200"]
    assert "no instances in this set" in lines[3]
    assert lines[4].startswith(ALL)


# --- the command ----------------------------------------------------------------------------


class OkReport:
    ok = True
    asset_id = "x"


def command_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A data root and manifest with a fake hash check; returns (data root, manifest)."""
    data_root = tmp_path / "data"
    data_root.mkdir()

    def fake_verify(*args: object, **kwargs: object) -> list[OkReport]:
        return [OkReport()]

    monkeypatch.setattr(cli, "verify_manifest", fake_verify)
    return data_root, write_manifest(tmp_path)


@pytest.mark.parametrize("dataset", ["absent", "train_set", "tin_ore_v2"])
def test_command_refuses_datasets_that_are_not_holdout_sets(
    dataset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, manifest = command_setup(tmp_path, monkeypatch)
    args = ["--data-root", str(data_root), "--manifest", str(manifest), "--dataset", dataset]
    assert cli.main(args) == cli.EXIT_UNUSABLE


def test_command_refuses_an_unlabelled_holdout_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, manifest = command_setup(tmp_path, monkeypatch)
    (data_root / "datasets" / "hold" / "images").mkdir(parents=True)
    args = ["--data-root", str(data_root), "--manifest", str(manifest), "--dataset", "hold"]
    assert cli.main(args) == cli.EXIT_UNUSABLE


def test_command_evaluates_a_holdout_set_and_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_root, manifest = command_setup(tmp_path, monkeypatch)
    dataset = data_root / "datasets" / "hold"
    write_holdout(dataset, {"a.png": "0 0.5 0.5 0.1 0.1\n", "neg.jpg": ""})
    seen: dict[str, object] = {}

    class FakeUltralytics:
        __version__ = "0.0-test"

    class FakeModel:
        names = NAMES

    def fake_setup(config_dir: Path) -> FakeUltralytics:
        return FakeUltralytics()

    def fake_load(module: object, weights: Path) -> FakeModel:
        return FakeModel()

    def fake_val(model: object, data_yaml: Path, **kwargs: object) -> ValResult:
        seen["val"] = (data_yaml, kwargs["image_dir"])
        metrics = {"ore_t3_tin_available": BoxMetrics(1, 1, 1, 0.8), ALL: BoxMetrics(1, 1, 1, 0.8)}
        return ValResult(names=NAMES, metrics=metrics)

    def fake_predict(model: object, images: list[Path], **kwargs: object) -> list[AuditImage]:
        seen["images"] = [p.name for p in images]
        return [AuditImage(p.name, [], [pred(0, 0, 0.9)]) for p in images]

    monkeypatch.setattr(cli, "configure_ultralytics", fake_setup)
    monkeypatch.setattr(cli, "load_model", fake_load)
    monkeypatch.setattr(cli, "run_val", fake_val)
    monkeypatch.setattr(cli, "run_audit_predictions", fake_predict)
    args = ["--data-root", str(data_root), "--manifest", str(manifest), "--dataset", "hold"]
    assert cli.main(args) == cli.EXIT_OK

    assert seen["val"] == (dataset / "data.yaml", "images")
    assert seen["images"] == ["a.png", "neg.jpg"]
    out = capsys.readouterr().out
    assert "holdout test set, all 2 images" in out
    assert "no instances in this set" in out
    assert "Lossy JPEG frames" in out
    assert "neg.jpg" in out
    assert "OK  evaluated 2 images of a holdout test set" in out
