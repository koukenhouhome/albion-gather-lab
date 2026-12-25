"""The zone reader on real lines (Issue #92, criteria 1, 4 and 5).

Needs the local dataset (AGL_DATA_ROOT), so it is skipped in CI. The test that learns zones needs
the optional `ocr` dependency group as well:

    uv run --group ocr pytest packages/agent/tests/test_zone_real.py
"""

import importlib.util
import os
from dataclasses import replace
from itertools import groupby
from pathlib import Path

import pytest

from agl_agent.ocr import MODEL_ID, load_recognizer
from agl_agent.zone.__main__ import DATASET_ID, EXIT_OK, main
from agl_agent.zone.evaluate import Sheet, load_sheets, play
from agl_contracts.assets import DATA_ROOT_ENV, MANIFEST_PATH, load_manifest

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / MANIFEST_PATH
CROSSINGS = "i60_s14-02"
"""Eight zone passages, about every 14 s, between Fractured Ground and Steppe Cross."""
ZONES = {"Prospector's Hope": 3, "Fractured Ground": 3, "Steppe Cross": 2}


@pytest.fixture(scope="module")
def data_root() -> Path:
    value = os.environ.get(DATA_ROOT_ENV)
    if not value:
        pytest.skip(f"{DATA_ROOT_ENV} is not set (no local assets, e.g. in CI)")
    if not (Path(value) / load_manifest(MANIFEST).get(DATASET_ID).path).exists():
        pytest.skip(f"{DATASET_ID} is not in {value}")
    return Path(value)


@pytest.fixture(scope="module")
def sheets(data_root: Path) -> dict[str, Sheet]:
    path = data_root / load_manifest(MANIFEST).get(DATASET_ID).path
    return {sheet.name: sheet for sheet in load_sheets(path)}


def test_no_labelled_line_gives_a_wrong_zone(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--manifest", str(MANIFEST), "--data-root", str(data_root)]) == EXIT_OK
    assert "wrong" in capsys.readouterr().out


def test_eight_passages_never_show_the_old_zone(sheets: dict[str, Sheet]) -> None:
    sheet = sheets[CROSSINGS]
    visits = [zone for zone, _ in groupby(line.zone for line in sheet.lines)]
    assert visits == ["Steppe Cross", None, "Fractured Ground", None] * 4 + ["Steppe Cross"]
    score = play(sheet)
    assert (score.wrong, score.found_wrongly, score.late) == ([], [], [])
    assert score.unknown == 2 * 9  # two looks of every visit pass before it is confirmed


def test_a_tooltip_over_the_name_teaches_nothing(data_root: Path, sheets: dict[str, Sheet]) -> None:
    """Cover more and more of the right end of real lines: no cut-off name may be learned."""
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("the ocr dependency group is not installed (uv run --group ocr)")
    if not (data_root / load_manifest(MANIFEST).get(MODEL_ID).path).exists():
        pytest.skip(f"{MODEL_ID} is not in {data_root}")
    recognizer = load_recognizer(data_root, MANIFEST)
    for start in (130, 150, 170, 190, 210):
        lines = tuple(
            replace(line, picture=line.picture.copy()) for line in sheets[CROSSINGS].lines
        )
        for line in lines:
            line.picture[:, start:] = 20
        score = play(Sheet("covered", lines), lambda: recognizer, from_nothing=True)
        assert (score.learned, score.wrong) == ([], [])


def test_learning_from_nothing_finds_the_right_names_and_no_others(
    data_root: Path, sheets: dict[str, Sheet]
) -> None:
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("the ocr dependency group is not installed (uv run --group ocr)")
    if not (data_root / load_manifest(MANIFEST).get(MODEL_ID).path).exists():
        pytest.skip(f"{MODEL_ID} is not in {data_root}")
    recognizer = load_recognizer(data_root, MANIFEST)
    learned: dict[str, int | None] = {}
    for name in (CROSSINGS, "i60_s14-04", "i46_s6-05"):
        score = play(sheets[name], lambda: recognizer, from_nothing=True)
        assert score.wrong == []
        learned |= {zone.name: zone.tier for zone in score.learned}
    assert learned == ZONES
