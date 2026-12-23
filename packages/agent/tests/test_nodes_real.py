"""The live node detection path agrees with baseline_eval on the tin holdout set (Issue #87,
criteria 2 and 3).

Needs the local assets (AGL_DATA_ROOT) and the optional `detect` dependency group, so it is
skipped in CI and in `npm run verify`. Run it with:

    uv run --group detect pytest packages/agent/tests/test_nodes_real.py
"""

import importlib.util
import os
from pathlib import Path

import pytest

from agl_agent.nodes.__main__ import DATASET_ID, EXIT_OK, MODEL_ID, main
from agl_contracts.assets import DATA_ROOT_ENV, MANIFEST_PATH, load_manifest

ROOT = Path(__file__).resolve().parents[3]


def test_live_path_matches_baseline_eval_and_is_timed(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    value = os.environ.get(DATA_ROOT_ENV)
    if not value:
        pytest.skip(f"{DATA_ROOT_ENV} is not set (no local assets, e.g. in CI)")
    manifest = ROOT / MANIFEST_PATH
    assets = load_manifest(manifest)
    for asset_id in (MODEL_ID, DATASET_ID):
        if not (Path(value) / assets.get(asset_id).path).exists():
            pytest.skip(f"{asset_id} is not in {value}")
    if importlib.util.find_spec("ultralytics") is None:
        pytest.skip("the detect dependency group is not installed (uv run --group detect)")
    for name in ("YOLO_CONFIG_DIR", "YOLO_OFFLINE"):
        monkeypatch.setenv(name, "")

    assert main(["--manifest", str(manifest), "--runs", "20"]) == EXIT_OK

    out = capsys.readouterr().out
    assert "OK  live path within 0.01" in out
    assert "observe_frame FP32" in out
    assert "observe_frame FP16" in out
