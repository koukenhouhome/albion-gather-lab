"""The only module that imports Ultralytics (Issue #33; moved out of `baseline_eval.runner` by #89
so the workbench can load the live detector without importing the evaluation tools, ADR 0012
decision 9).

Ultralytics is AGPL-3.0 and lives in the optional `detect` dependency group (license review in
Issue #33), so it is imported at run time through importlib: the rest of agl_agent never depends
on it, and pyright and CI, which do not install the group, never see it. Its objects are treated
as `Any` and converted to plain Python values by the callers in this package and
`agl_agent.baseline_eval.runner`.

Before the import, `configure_ultralytics` keeps Ultralytics off the network and out of AppData:
YOLO_OFFLINE skips its online checks, `sync=False` turns off its usage analytics (on by default),
and YOLO_CONFIG_DIR moves its settings and font cache out of AppData (global machine rule).
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Settings of the old V2 evaluation (model card `docs/models/tin_ore_v2.md`).
IMGSZ = 960
NMS_IOU = 0.7
MAX_DET = 100


class DetectGroupMissingError(RuntimeError):
    """Ultralytics is not installed: run through `uv run --group detect`."""


def configure_ultralytics(config_dir: Path) -> Any:
    """Set the environment, import Ultralytics and turn off analytics; returns the module."""
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    os.environ["YOLO_OFFLINE"] = "1"
    try:
        module: Any = importlib.import_module("ultralytics")
    except ModuleNotFoundError as error:
        raise DetectGroupMissingError(
            "ultralytics is not installed; run through `uv run --group detect` (the "
            "evaluation commands, and the workbench when it runs the agent)"
        ) from error
    module.settings.update({"sync": False})
    return module


def ultralytics_version(module: Any) -> str:
    return str(module.__version__)


def load_model(module: Any, weights: Path) -> Any:
    return module.YOLO(str(weights))


def model_names(model: Any) -> dict[int, str]:
    names: Mapping[Any, Any] = model.names
    return {int(k): str(v) for k, v in names.items()}
