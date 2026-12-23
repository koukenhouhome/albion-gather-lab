"""Regression on real clips: the tracker's defaults judge every node of `node_done_tune_v1`
right, including the three `node_done` clips of the v0.1 demo (Issue #88, criterion 4).

Needs the local dataset (AGL_DATA_ROOT). The state tree and detector results come from the
evaluation's cache (`uv run --group detect python -m agl_agent.node_done --dataset
node_done_tune_v1` writes it); without the cache the `detect` group is needed to make it.
Skipped when neither is there, e.g. in CI.
"""

import importlib.util
import os
from pathlib import Path

import pytest

from agl_agent.node_done.__main__ import MODEL_ID
from agl_agent.node_done.labels import load_labels
from agl_agent.node_done.observe import default_cache, read_cache
from agl_agent.node_done.score import Verdict, run_all
from agl_agent.node_done.tracker import NodeDoneParams
from agl_contracts.assets import DATA_ROOT_ENV, MANIFEST_PATH, load_manifest

ROOT = Path(__file__).resolve().parents[3]
DATASET = "node_done_tune_v1"
V01_DEMO = ("v01-n1", "v01-n2", "v01-n3")
"""The clips of the three `node_done` decisions of #41 (docs/trials/2026-12-23-v01-demo.md)."""


def test_every_tune_node_and_the_v01_demo_clips_are_judged_right() -> None:
    value = os.environ.get(DATA_ROOT_ENV)
    if not value:
        pytest.skip(f"{DATA_ROOT_ENV} is not set (no local assets, e.g. in CI)")
    data_root = Path(value)
    manifest = load_manifest(ROOT / MANIFEST_PATH)
    dataset = manifest.get(DATASET)
    directory = data_root / dataset.path
    if not directory.is_dir():
        pytest.skip(f"{DATASET} is not in {value}")
    cache = default_cache(
        data_root, DATASET, dataset.sha256, MODEL_ID, manifest.get(MODEL_ID).sha256
    )
    if not cache.is_file():
        if importlib.util.find_spec("ultralytics") is None:
            pytest.skip(f"no cache {cache.name} and no detect group to make it")
        from agl_agent.node_done.__main__ import main

        main(["--dataset", DATASET, "--manifest", str(ROOT / MANIFEST_PATH)])

    results = run_all(load_labels(directory), read_cache(cache), NodeDoneParams())

    wrong = [
        (r.episode.episode, r.verdict.value) for r in results if r.verdict is not Verdict.RIGHT
    ]
    assert wrong == []
    names = {r.episode.episode for r in results}
    assert set(V01_DEMO) <= names
    for result in results:
        assert result.delay_s is not None
        assert 0.0 <= result.delay_s <= 1.5
