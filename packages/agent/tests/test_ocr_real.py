"""The real recogniser on real pictures (Issue #136, criteria 2 and 4).

Needs the local assets (AGL_DATA_ROOT) and the optional `ocr` dependency group, so it is skipped
in CI and in `npm run verify`. Run it with:

    uv run --group ocr pytest packages/agent/tests/test_ocr_real.py
"""

import csv
import importlib.util
import os
from itertools import groupby
from pathlib import Path

import pytest

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr import (
    MODEL_ID,
    TARGET_NAME_PICTURE,
    RecognizedText,
    TextReader,
    TextRecognizer,
    check_name,
    load_recognizer,
    target_name_image,
)
from agl_agent.ocr.__main__ import DATASET_ID, EXIT_OK, main
from agl_agent.state import ENGAGED, classify_frame, load_frame
from agl_contracts.assets import DATA_ROOT_ENV, MANIFEST_PATH, load_manifest

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / MANIFEST_PATH
SEGMENT = Path("recordings") / "i60" / "s14-04"
FIGHT = slice(690, 940, 5)
"""Indices of the frames of a fight with three different targets, one after the other."""


@pytest.fixture
def data_root() -> Path:
    value = os.environ.get(DATA_ROOT_ENV)
    if not value:
        pytest.skip(f"{DATA_ROOT_ENV} is not set (no local assets, e.g. in CI)")
    assets = load_manifest(MANIFEST)
    for asset_id in (MODEL_ID, DATASET_ID):
        if not (Path(value) / assets.get(asset_id).path).exists():
            pytest.skip(f"{asset_id} is not in {value}")
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("the ocr dependency group is not installed (uv run --group ocr)")
    return Path(value)


def test_every_labelled_name_is_read_right(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = ["--manifest", str(MANIFEST), "--data-root", str(data_root), "--runs", "20"]
    assert main(arguments) == EXIT_OK
    assert "names read right in every picture: 9/9" in capsys.readouterr().out


class Counting:
    """Passes pictures on to the real recogniser and counts them."""

    def __init__(self, recognizer: TextRecognizer) -> None:
        self._recognizer = recognizer
        self.model = recognizer.model
        self.model_version = recognizer.model_version
        self.calls = 0

    def recognize(self, image: BgrImage) -> RecognizedText:
        self.calls += 1
        return self._recognizer.recognize(image)


def test_a_fight_with_three_targets_takes_three_recognitions(data_root: Path) -> None:
    directory = data_root / SEGMENT
    if not (directory / "frames.csv").is_file():
        pytest.skip(f"{SEGMENT} is not in {data_root}")
    with (directory / "frames.csv").open(encoding="utf-8", newline="") as file:
        files = [row["file"] for row in csv.DictReader(file)][FIGHT]
    recognizer = Counting(load_recognizer(data_root, MANIFEST))
    seen: list[str] = []
    with TextReader(lambda: recognizer) as reader:
        for index, name in enumerate(files):
            frame = load_frame(directory / name, index)
            if ENGAGED not in classify_frame(frame).states:
                continue
            image = target_name_image(frame)
            assert image is not None
            if reader.read(image) is None:
                assert reader.wait_idle(5.0)
            text = reader.read(image)
            assert text is not None
            seen.append(text.text)
    assert len(seen) > 20
    assert [name for name, _ in groupby(seen)] == ["偷猎者", "纵火者", "土拨鼠", "纵火者"]
    assert recognizer.calls == 3  # the arsonist's second time is answered from memory


def test_a_name_is_sure_until_something_covers_a_part_of_it(data_root: Path) -> None:
    """A tooltip in the plate's own colour is the worst case (Issue #127)."""
    recognizer = load_recognizer(data_root, MANIFEST)
    dataset = data_root / load_manifest(MANIFEST).get(DATASET_ID).path
    with (dataset / "labels.csv").open(encoding="utf-8", newline="") as file:
        sources = {row["name"]: row["source"] for row in csv.DictReader(file)}
    assert len(sources) == 9
    for name, source in sources.items():
        if not (data_root / source).is_file():
            pytest.skip(f"{source} is not in {data_root}")
        picture = TARGET_NAME_PICTURE.cut(load_frame(data_root / source, 0))[..., :3].copy()
        whole = check_name(recognizer, picture)
        assert (whole.text, whole.sure) == (name, True)
        for hidden in (slice(52, None), slice(0, 44)):
            covered = picture.copy()
            covered[:, hidden] = (174, 204, 233)
            assert not check_name(recognizer, covered).sure, name
