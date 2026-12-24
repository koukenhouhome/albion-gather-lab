"""Around the recogniser: input, decoding, the name's picture, loading, scoring (Issue #136).

Uses a fake ONNX session, so it needs neither the `ocr` dependency group nor the model."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr import (
    TARGET_NAME_RECT,
    OcrGroupMissingError,
    OcrModelError,
    RecognizedChar,
    RecognizedText,
    load_recognizer,
    target_name_image,
)
from agl_agent.ocr.check import edit_distance
from agl_agent.ocr.evaluate import (
    ORIGIN,
    NameDatasetError,
    format_scores,
    load_names,
    score,
)
from agl_agent.ocr.ppocr import PpOcrRecognizer, decode, model_input
from agl_agent.ocr.spelling import edit_distance
from agl_agent.ocr.testing import FakeTextRecognizer, reading
from agl_contracts import ClientGeometry, ScreenPoint
from agl_contracts.assets import hash_file
from agl_io.testing import make_frame

CLASSES = ("", "黑", "斑", "羚", " ")


def steps(*best: tuple[int, float]) -> NDArray[np.float32]:
    """Probabilities (steps, classes) whose best class and value per step are given."""
    table = np.zeros((len(best), len(CLASSES)), dtype=np.float32)
    for row, (index, value) in enumerate(best):
        table[row, index] = value
    return table


class FakeSession:
    def __init__(self, output: NDArray[np.float32]) -> None:
        self.output = output
        self.inputs: list[NDArray[np.float32]] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="x")]

    def run(self, names: None, feed: dict[str, NDArray[np.float32]]) -> list[NDArray[np.float32]]:
        self.inputs.append(feed["x"])
        return [self.output[np.newaxis]]


def test_the_text_and_confidence_come_from_the_characters() -> None:
    characters = (RecognizedChar("黑", 0.9), RecognizedChar("羚", 0.4))
    text = RecognizedText(characters, "ppocrv5_mobile_rec", "sha256:da72dc72ca4d")
    assert text.text == "黑羚"
    assert text.confidence == 0.4  # the least certain character, not the average
    assert RecognizedText((), "m", "1").confidence == 0.0


def test_decoding_merges_repeats_and_drops_blanks() -> None:
    read = decode(
        steps((0, 0.9), (1, 0.8), (1, 0.7), (0, 0.9), (2, 0.6), (2, 0.9), (0, 1.0), (2, 0.5)),
        CLASSES,
    )
    assert "".join(char.text for char in read) == "黑斑斑"
    assert [round(char.confidence, 2) for char in read] == [0.8, 0.6, 0.5]
    assert decode(steps((0, 1.0), (0, 1.0)), CLASSES) == []


def test_a_table_that_does_not_fit_the_model_is_an_error() -> None:
    with pytest.raises(OcrModelError, match="for 4 classes"):
        decode(steps((1, 0.9)), CLASSES[:-1])


def test_the_input_is_48_high_padded_on_the_right_and_scaled_to_one() -> None:
    values = model_input(np.full((18, 108, 3), 255, dtype=np.uint8))
    assert values.shape == (1, 3, 48, 320)
    assert values.dtype == np.float32
    assert (values[..., :288] == 1.0).all()  # 108 * 48 / 18
    assert (values[..., 288:] == 0.0).all()
    assert model_input(np.zeros((20, 260, 3), dtype=np.uint8)).shape == (1, 3, 48, 624)


@pytest.mark.parametrize("shape", [(18, 108), (18, 108, 4), (0, 108, 3)])
def test_other_pictures_are_rejected(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="BGR"):
        model_input(np.zeros(shape, dtype=np.uint8))


def test_the_recogniser_names_its_model_and_exact_weights() -> None:
    session = FakeSession(steps((1, 0.9), (2, 0.8), (3, 0.7)))
    recognizer = PpOcrRecognizer(session, CLASSES, asset_id="m", sha256="da72dc72ca4dc2" + "0" * 50)
    result = recognizer.recognize(np.zeros((18, 108, 3), dtype=np.uint8))
    assert (result.text, result.model, result.model_version) == (
        "黑斑羚",
        "m",
        "sha256:da72dc72ca4d",
    )
    assert result.confidence == pytest.approx(0.7)
    assert session.inputs[0].shape == (1, 3, 48, 320)


def frame_pixels(width: int = 1920, height: int = 1080) -> NDArray[np.uint8]:
    return np.zeros((height, width, 4), dtype=np.uint8)


def test_the_name_picture_is_the_plate_in_grey() -> None:
    pixels = frame_pixels()
    rect = TARGET_NAME_RECT
    pixels[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width] = (170, 200, 230, 255)
    geometry = ClientGeometry(origin=ScreenPoint(x=0, y=0), width=1920, height=1080)
    image = target_name_image(make_frame(1, 0, geometry, pixels))
    assert image is not None
    assert image.shape == (18, 108, 3)
    assert (image == image[0, 0, 0]).all()
    assert 195 < int(image[0, 0, 0]) < 215


def test_no_name_picture_for_an_uncalibrated_client_size() -> None:
    geometry = ClientGeometry(origin=ScreenPoint(x=0, y=0), width=1280, height=720)
    assert target_name_image(make_frame(1, 0, geometry, frame_pixels(1280, 720))) is None


def test_loading_without_the_dependency_group_says_how_to_get_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str) -> Any:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(OcrGroupMissingError, match="--group ocr"):
        load_recognizer(tmp_path)


def write_manifest(root: Path, data: Path) -> Path:
    weights = data / "models" / "ppocrv5_mobile_rec" / "inference.onnx"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    table = weights.with_name("inference.yml")
    table.write_text("PostProcess:\n  character_dict: []\n", encoding="utf-8")
    entry, companion = hash_file(weights), hash_file(table)
    manifest = root / "assets" / "manifest.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        f"""schema_version = 1

[[assets]]
id = "ppocrv5_mobile_rec"
kind = "model"
description = "a text recogniser"
path = "models/ppocrv5_mobile_rec/inference.onnx"
size = {entry.size}
sha256 = "{entry.sha256}"
model_card = "docs/models/ppocrv5_mobile_rec.md"

[[assets.companions]]
path = "models/ppocrv5_mobile_rec/inference.yml"
size = {companion.size}
sha256 = "{companion.sha256}"
""",
        encoding="utf-8",
    )
    return manifest


def test_a_model_that_differs_from_the_manifest_is_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_module(name: str) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(importlib, "import_module", fake_module)
    data = tmp_path / "data"
    manifest = write_manifest(tmp_path / "repo", data)
    (data / "models" / "ppocrv5_mobile_rec" / "inference.yml").write_bytes(b"changed")
    with pytest.raises(OcrModelError, match="assets:verify"):
        load_recognizer(data, manifest)
    with pytest.raises(OcrModelError, match="cannot check"):
        load_recognizer(data, manifest, "nope")


@pytest.mark.parametrize(
    ("a", "b", "distance"),
    [("黑斑羚", "黑斑羚", 0), ("黑斑铃", "黑斑羚", 1), ("纵者", "纵火者", 1), ("", "土拨鼠", 3)],
)
def test_edit_distance(a: str, b: str, distance: int) -> None:
    assert edit_distance(a, b) == distance


def write_names(directory: Path, rows: dict[str, tuple[str, int]]) -> None:
    """A dataset of flat pictures; each name's pictures have their own brightness."""
    (directory / "images").mkdir(parents=True)
    lines = ["file,name"]
    for file, (name, value) in rows.items():
        picture = np.full((110, 290, 3), value, dtype=np.uint8)
        cv2.imwrite(str(directory / file), picture)
        lines.append(f"{file},{name}")
    (directory / "labels.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_names_are_scored_per_name_and_per_character(tmp_path: Path) -> None:
    write_names(
        tmp_path,
        {
            "images/a.png": ("黑斑羚", 50),
            "images/b.png": ("黑斑羚", 50),
            "images/c.png": ("纵火者", 150),
        },
    )
    names = load_names(tmp_path)
    assert [item.cut().shape for item in names] == [(18, 108, 3)] * 3

    def read(image: BgrImage) -> str:
        return "黑斑羚" if image[0, 0, 0] < 100 else "纵者"

    impala, arsonist = score(FakeTextRecognizer(read=read), names)
    assert (impala.pictures, impala.right, impala.shifted, impala.shifted_right) == (2, 2, 48, 48)
    assert (arsonist.right, arsonist.wrong_characters, arsonist.readings) == (0, 1, ("纵者",))
    text = format_scores([impala, arsonist])
    assert "names read right in every picture: 1/2" in text
    assert "pictures read right: 2/3" in text
    assert "characters read right: 8/9" in text


def test_a_shift_moves_the_rectangle_over_the_picture(tmp_path: Path) -> None:
    write_names(tmp_path, {"images/a.png": ("黑", 0)})
    (item,) = load_names(tmp_path)
    x, y = TARGET_NAME_RECT.x - ORIGIN[0], TARGET_NAME_RECT.y - ORIGIN[1]
    item.picture[y, x] = 255
    assert item.cut()[0, 0, 0] == 255
    assert item.cut(dx=-1, dy=-2)[2, 1, 0] == 255


def test_unusable_labels_are_an_error(tmp_path: Path) -> None:
    with pytest.raises(NameDatasetError):
        load_names(tmp_path)
    (tmp_path / "labels.csv").write_text("file,name\nimages/missing.png,黑\n", encoding="utf-8")
    with pytest.raises(OSError, match="missing"):
        load_names(tmp_path)


def test_the_fake_recogniser_reads_like_the_real_one() -> None:
    result = reading("偷猎者", 0.85)
    assert (result.text, result.confidence) == ("偷猎者", 0.85)
