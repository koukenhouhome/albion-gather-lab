"""Load the rule agent's node detector for the real workbench (Issue #89).

The V2 tin model runs on Ultralytics, which lives in the optional `detect` dependency group (ADR
0009, Issue #54). The workbench itself runs without it; only to run the agent is it started with
`uv run --group detect python -m agl_workbench`. Without the group the agent cannot start, and
the page and `start_agent` say why. The weights are checked against the asset manifest when the
agent starts, on its own thread, not when the workbench starts: hashing them takes a moment.
"""

import importlib.util
import os
from pathlib import Path
from typing import Final

from agl_agent.nodes import NodeDetector
from agl_contracts.assets import (
    MANIFEST_PATH,
    ManifestError,
    ModelAsset,
    load_manifest,
    repository_root,
    verify_manifest,
)
from agl_workbench.agent_task import DetectorFactory

MODEL_ID: Final = "tin_ore_v2"
CONFIG_DIR_ENV: Final = "YOLO_CONFIG_DIR"
NO_DETECT_GROUP: Final = (
    "the workbench runs without the detect group; to run the agent, start it with "
    "`uv run --group detect python -m agl_workbench`"
)


class DetectorError(RuntimeError):
    """The weights differ from the manifest, or the model cannot be loaded."""


def node_detector(
    data_root: Path, manifest_path: Path = Path(MANIFEST_PATH)
) -> tuple[DetectorFactory | None, str]:
    """A factory for the live detector, or None and why there is none."""
    if importlib.util.find_spec("ultralytics") is None:
        return None, NO_DETECT_GROUP
    try:
        manifest = load_manifest(manifest_path)
        model = manifest.get(MODEL_ID)
    except (OSError, ManifestError, KeyError) as error:
        return None, f"cannot read the asset manifest {manifest_path}: {error}"
    if not isinstance(model, ModelAsset):
        return None, f"{MODEL_ID} is not a model in {manifest_path}"

    def load() -> NodeDetector:
        reports = verify_manifest(manifest, data_root, repository_root(manifest_path), [MODEL_ID])
        if not all(report.ok for report in reports):
            raise DetectorError(f"{MODEL_ID} differs from the manifest; run: npm run assets:verify")
        # Imported here: only this path needs the detect group.
        from agl_agent.nodes.ultralytics_detector import UltralyticsNodeDetector

        value = os.environ.get(CONFIG_DIR_ENV)
        config_dir = Path(value) if value else data_root / "cache" / "ultralytics"
        return UltralyticsNodeDetector.load(
            data_root / model.path, config_dir=config_dir, asset_id=MODEL_ID, sha256=model.sha256
        )

    return load, ""
