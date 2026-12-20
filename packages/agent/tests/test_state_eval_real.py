"""The evaluation command on the real holdout sets (Issue #46).

Needs the local assets (AGL_DATA_ROOT), so it is skipped in CI. It only checks that the labels are
valid and the command runs: the scores are read from the command's output, never asserted here,
so that no test pushes anyone to tune the detection elements on the holdout frames (ADR 0012,
decision 8).
"""

import os
from pathlib import Path

import pytest

from agl_agent.state_eval.__main__ import DEFAULT_DATASETS, EXIT_UNUSABLE, main
from agl_contracts.assets import DATA_ROOT_ENV, MANIFEST_PATH, load_manifest

ROOT = Path(__file__).resolve().parents[3]


def test_command_runs_on_the_labelled_holdout_sets() -> None:
    value = os.environ.get(DATA_ROOT_ENV)
    if not value:
        pytest.skip(f"{DATA_ROOT_ENV} is not set (no local assets, e.g. in CI)")
    manifest = ROOT / MANIFEST_PATH
    assets = load_manifest(manifest)
    for dataset in DEFAULT_DATASETS:
        if not (Path(value) / assets.get(dataset).path / "labels.csv").is_file():
            pytest.skip(f"{dataset} is not in {value}")
    assert main(["--manifest", str(manifest)]) != EXIT_UNUSABLE
