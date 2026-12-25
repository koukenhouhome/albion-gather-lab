"""The replay on the saved pictures of the v0.1 demo (Issue #90, criteria 1 and 2).

Needs the demo's frames (AGL_DATA_ROOT) and the optional `detect` dependency group, so it is
skipped in CI and in `npm run verify`. Run it with:

    uv run --group detect pytest packages/workbench/tests/test_replay_real.py
"""

import importlib.util
import os
from pathlib import Path

import pytest

from agl_contracts.assets import DATA_ROOT_ENV, MANIFEST_PATH
from agl_workbench.replay import Case, main, read_sample

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = Path(__file__).parent / "data" / "replay-v01-demo.jsonl"
RUN = "20261223-082120-3d84"


def _seen(cases: list[Case]) -> list[object]:
    """What the agent is shown, without the times and scores that vary from run to run.

    The tree's version is left out too: it goes up with every change of the tree, and what the
    sample must keep is what the tree concludes, which is compared (the snapshot's path)."""
    return [
        (
            case.record,
            case.request,
            look.snapshot.model_dump(exclude={"tree_version"}),
            [n.box.center for n in look.nodes.nodes],
        )
        for case in cases
        for look in case.looks
    ]


def test_the_pictures_give_the_sample_and_the_same_verdicts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    value = os.environ.get(DATA_ROOT_ENV)
    if not value or not (Path(value) / "frames" / RUN).is_dir():
        pytest.skip(f"the frames of {RUN} are not in {DATA_ROOT_ENV}")
    if importlib.util.find_spec("ultralytics") is None:
        pytest.skip("the detect dependency group is not installed (uv run --group detect)")
    for name in ("YOLO_CONFIG_DIR", "YOLO_OFFLINE"):
        monkeypatch.setenv(name, "")
    fresh = tmp_path / "sample.jsonl"

    argv = ["--from", "2026-12-23", "--run", RUN, "--manifest", str(ROOT / MANIFEST_PATH)]
    assert main([*argv, "--save-sample", str(fresh)]) == 0

    assert "agrees: 5, differs (known): 1" in capsys.readouterr().out
    assert _seen(read_sample(fresh)) == _seen(read_sample(SAMPLE))
