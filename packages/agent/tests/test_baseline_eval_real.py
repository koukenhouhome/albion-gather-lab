"""V2 on the real validation split reproduces the old report (Issue #33, criteria 1 to 3).

Needs the local assets (AGL_DATA_ROOT) and the optional `detect` dependency group, so it is
skipped in CI and in `npm run verify`. Run it with:

    uv run --group detect pytest packages/agent/tests/test_baseline_eval_real.py
"""

import importlib.util
import os
import tomllib
from pathlib import Path

import pytest

from agl_agent.baseline_eval.__main__ import DATASET_ID, EXIT_OK, MODEL_ID, main
from agl_contracts.assets import DATA_ROOT_ENV, MANIFEST_PATH, load_manifest

ROOT = Path(__file__).resolve().parents[3]


def test_v2_reproduces_the_old_validation_report(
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

    # main() sets these for Ultralytics. setenv records their old state (also "absent"), so
    # monkeypatch restores it after the test; an empty YOLO_CONFIG_DIR means "use the default".
    for name in ("YOLO_CONFIG_DIR", "YOLO_OFFLINE"):
        monkeypatch.setenv(name, "")
    assert main(["--manifest", str(manifest)]) == EXIT_OK
    out = capsys.readouterr().out
    assert f"ultralytics {_pinned_ultralytics()}" in out
    assert "> tolerance" not in out


def _pinned_ultralytics() -> str:
    """The version the `detect` group pins, so this test follows pyproject.toml (Issue #54)."""
    with (ROOT / "pyproject.toml").open("rb") as file:
        groups = tomllib.load(file)["dependency-groups"]
    pins = [spec for spec in groups["detect"] if spec.startswith("ultralytics==")]
    assert len(pins) == 1, f"expected one ultralytics== pin in the detect group, got {pins}"
    return pins[0].removeprefix("ultralytics==")
