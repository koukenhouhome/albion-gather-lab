"""PP-OCRv5 text line recognition on ONNX Runtime (Issue #136, ADR 0015).

Needs the optional `ocr` dependency group, imported at run time through importlib: the rest of
agl_agent never depends on it, and pyright and CI, which do not install the group, never see it.
Its objects are treated as `Any` and converted to plain values here.

The model (docs/models/ppocrv5_mobile_rec.md) takes one text line, 48 pixels high, and gives for
each of its time steps a probability per class. Class 0 is the CTC blank, then come the entries
of the character table in `inference.yml`, and the last class is a space.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.nodes.detector import BgrImage, model_version_from_sha256
from agl_agent.ocr.recognizer import RecognizedChar, RecognizedText
from agl_contracts.assets import (
    MANIFEST_PATH,
    ManifestError,
    ModelAsset,
    load_manifest,
    repository_root,
    verify_manifest,
)

MODEL_ID: Final = "ppocrv5_mobile_rec"
CONFIG_NAME: Final = "inference.yml"
"""The model's own settings file next to the weights; only its character table is used."""

INPUT_HEIGHT: Final = 48
MIN_INPUT_WIDTH: Final = 320
"""Shorter lines are padded to this width, as the model was trained."""
MAX_INPUT_WIDTH: Final = 3200
THREADS: Final = 2
"""Few on purpose: the game and the capture need the CPU more than a name needs 5 ms."""
_ERRORS_ONLY: Final = 3


class OcrGroupMissingError(RuntimeError):
    """ONNX Runtime is not installed: run through `uv run --group ocr`."""


class OcrModelError(RuntimeError):
    """The model is missing, differs from the asset manifest, or does not fit this code."""


def _import(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        raise OcrGroupMissingError(
            f"{name} is not installed; run through `uv run --group ocr`"
        ) from error


def model_input(image: BgrImage) -> NDArray[np.float32]:
    """The picture as the model takes it: 48 pixels high, values -1 to 1, zeros on the right."""
    if image.ndim != 3 or image.shape[2] != 3 or 0 in image.shape:
        raise ValueError(f"expected a BGR picture (h, w, 3), got shape {image.shape}")
    height, width = image.shape[:2]
    scaled = min(max(1, round(INPUT_HEIGHT * width / height)), MAX_INPUT_WIDTH)
    line = cv2.resize(image, (scaled, INPUT_HEIGHT), interpolation=cv2.INTER_LINEAR)
    values = np.zeros((1, 3, INPUT_HEIGHT, max(scaled, MIN_INPUT_WIDTH)), dtype=np.float32)
    values[0, :, :, :scaled] = line.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1.0
    return values


def decode(probabilities: NDArray[np.float32], classes: Sequence[str]) -> list[RecognizedChar]:
    """Greedy CTC decoding: the best class of every step, repeats merged, blanks dropped.

    `probabilities` is (steps, classes); `classes[0]` stands for the blank. A character's
    confidence is its probability at the first step it appears in.
    """
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise OcrModelError(
            f"the model gives {probabilities.shape} probabilities for {len(classes)} classes"
        )
    best = [int(index) for index in probabilities.argmax(axis=1)]
    characters: list[RecognizedChar] = []
    previous = 0
    for step, index in enumerate(best):
        if index not in (0, previous):
            confidence = min(max(float(probabilities[step, index]), 0.0), 1.0)
            characters.append(RecognizedChar(classes[index], confidence))
        previous = index
    return characters


def read_classes(config: Path) -> tuple[str, ...]:
    """Every class of the model in order: the blank, the character table, the space."""
    yaml = _import("yaml")
    # The C loader reads the 18,383 entries in 0.2 s instead of 2 s.
    loader: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    try:
        with config.open(encoding="utf-8") as file:
            table: Any = yaml.load(file, Loader=loader)["PostProcess"]["character_dict"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise OcrModelError(f"cannot read the character table in {config}: {error}") from error
    return ("", *(str(entry) for entry in table), " ")


class PpOcrRecognizer:
    """A PP-OCRv5 recognition model, run on the CPU, one picture at a time."""

    def __init__(self, session: Any, classes: Sequence[str], *, asset_id: str, sha256: str) -> None:
        self._session = session
        self._input_name = str(session.get_inputs()[0].name)
        self._classes = tuple(classes)
        self._asset_id = asset_id
        self._version = model_version_from_sha256(sha256)

    @classmethod
    def load(cls, weights: Path, *, asset_id: str, sha256: str) -> PpOcrRecognizer:
        """Load the weights and the character table next to them (about half a second).

        The caller checks the files against the asset manifest first; `load_recognizer` does.
        """
        ort = _import("onnxruntime")
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        # Idle threads sleep instead of spinning: a name is read now and then, not in a loop.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.log_severity_level = _ERRORS_ONLY  # it warns about unused initialisers
        try:
            session = ort.InferenceSession(
                str(weights), options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:  # ONNX Runtime has no public base class for its errors
            raise OcrModelError(f"cannot load {weights}: {error}") from error
        classes = read_classes(weights.with_name(CONFIG_NAME))
        return cls(session, classes, asset_id=asset_id, sha256=sha256)

    @property
    def model(self) -> str:
        return self._asset_id

    @property
    def model_version(self) -> str:
        return self._version

    def recognize(self, image: BgrImage) -> RecognizedText:
        outputs: Any = self._session.run(None, {self._input_name: model_input(image)})
        probabilities = np.asarray(outputs[0][0], dtype=np.float32)
        return RecognizedText(
            characters=tuple(decode(probabilities, self._classes)),
            model=self._asset_id,
            model_version=self._version,
        )


def load_recognizer(
    data_root: Path, manifest_path: Path = Path(MANIFEST_PATH), model_id: str = MODEL_ID
) -> PpOcrRecognizer:
    """Check the model's files against the asset manifest, then load it.

    Raises `OcrGroupMissingError` or `OcrModelError`, each saying what to do about it."""
    _import("onnxruntime")  # before hashing the files
    try:
        manifest = load_manifest(manifest_path)
        asset = manifest.get(model_id)
        reports = verify_manifest(manifest, data_root, repository_root(manifest_path), [model_id])
    except (OSError, ManifestError, KeyError) as error:
        raise OcrModelError(f"cannot check {model_id} in {manifest_path}: {error}") from error
    if not isinstance(asset, ModelAsset):
        raise OcrModelError(f"{model_id} is not a model in {manifest_path}")
    if not all(report.ok for report in reports):
        raise OcrModelError(
            f"{model_id} is missing or differs from the manifest; run: npm run assets:verify"
        )
    return PpOcrRecognizer.load(data_root / asset.path, asset_id=model_id, sha256=asset.sha256)
