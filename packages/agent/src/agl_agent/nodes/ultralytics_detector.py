"""The V2 tin ore detector on Ultralytics, for the live path (Issue #87).

Needs the optional `detect` dependency group. Ultralytics itself is imported only by
`agl_agent.nodes.yolo` (Issue #33 license review; moved there from `baseline_eval.runner` by #89):
this module gets the model from `yolo.load_model` and treats it as `Any`, converting results to
plain values right here.

Settings match the baseline evaluation (docs/models/tin_ore_v2.md): imgsz 960, NMS IoU 0.7,
at most 100 detections, FP32 by default (Issue #87, decision 3).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agl_agent.nodes.detector import (
    DEFAULT_MIN_CONFIDENCE,
    BgrImage,
    RawDetection,
    model_version_from_sha256,
)
from agl_agent.nodes.yolo import (
    IMGSZ,
    MAX_DET,
    NMS_IOU,
    configure_ultralytics,
    load_model,
    model_names,
)


class UltralyticsNodeDetector:
    """A YOLO model from the asset manifest, run on one BGR image at a time."""

    def __init__(
        self,
        model: Any,
        *,
        asset_id: str,
        sha256: str,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        fp16: bool = False,
        device: str = "0",
    ) -> None:
        self._model = model
        self._names = model_names(model)
        self._asset_id = asset_id
        self._version = model_version_from_sha256(sha256)
        self._min_confidence = min_confidence
        self._fp16 = fp16
        self._device = device

    @classmethod
    def load(
        cls,
        weights: Path,
        *,
        config_dir: Path,
        asset_id: str,
        sha256: str,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        fp16: bool = False,
        device: str = "0",
    ) -> UltralyticsNodeDetector:
        """Import Ultralytics (offline, no analytics, settings in `config_dir`), load weights.

        The caller checks the weights against the asset manifest first.
        """
        module = configure_ultralytics(config_dir)
        return cls(
            load_model(module, weights),
            asset_id=asset_id,
            sha256=sha256,
            min_confidence=min_confidence,
            fp16=fp16,
            device=device,
        )

    @property
    def model(self) -> str:
        return self._asset_id

    @property
    def model_version(self) -> str:
        return self._version

    @property
    def names(self) -> Mapping[int, str]:
        return self._names

    @property
    def min_confidence(self) -> float:
        return self._min_confidence

    @property
    def fp16(self) -> bool:
        return self._fp16

    def detect(self, image: BgrImage) -> Sequence[RawDetection]:
        results: list[Any] = self._model.predict(
            source=image,
            imgsz=IMGSZ,
            conf=self._min_confidence,
            iou=NMS_IOU,
            max_det=MAX_DET,
            quantize=16 if self._fp16 else None,
            device=self._device,
            verbose=False,
            stream=False,
        )
        (result,) = results
        boxes: Any = result.boxes
        detections: list[RawDetection] = []
        for c, conf, xyxy in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
        ):
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            detections.append(RawDetection(int(c), float(conf), x1, y1, x2, y2))
        return detections
