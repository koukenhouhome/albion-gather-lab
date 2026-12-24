"""Regression on real clips: the tracker's defaults judge every node of `node_done_tune_v1`
right, including the three `node_done` clips of the v0.1 demo (Issue #88, criterion 4), also
with a made-up live node beside the gathered one (Issue #106, criterion 3); and every episode of
`node_done_tune_v2`, whose nodes really have neighbours, tooltips and a broken-off gathering.

Needs the local dataset (AGL_DATA_ROOT). The state tree and detector results come from the
evaluation's cache (`uv run --group detect python -m agl_agent.node_done --dataset
<the set>` writes it); without the cache the `detect` group is needed to make it.
Skipped when neither is there, e.g. in CI.
"""

import importlib.util
import math
import os
from pathlib import Path
from statistics import median

import pytest

from agl_agent.node_done.__main__ import MODEL_ID
from agl_agent.node_done.labels import Episode, NodeDoneLabels, load_labels
from agl_agent.node_done.observe import Observed, default_cache, read_cache
from agl_agent.node_done.score import Verdict, run_all, run_episode
from agl_agent.node_done.tracker import LIVE_LABELS, NodeDoneParams
from agl_agent.state import GAME_LAYER, GATHERING
from agl_contracts import ClientBox, DetectedNode
from agl_contracts.assets import DATA_ROOT_ENV, MANIFEST_PATH, load_manifest

ROOT = Path(__file__).resolve().parents[3]
DATASET = "node_done_tune_v1"
V01_DEMO = ("v01-n1", "v01-n2", "v01-n3")
"""The clips of the three `node_done` decisions of #41 (docs/trials/2026-12-23-v01-demo.md)."""


HIDDEN = "s14-04-n1"
"""Hidden by the mount all the time it is gathered: judged by the radius alone."""
PLAYER = NodeDoneParams().player
SAME_PLACE_PX = NodeDoneParams().same_place_px


def _load(dataset_id: str) -> tuple[NodeDoneLabels, list[Observed]]:
    value = os.environ.get(DATA_ROOT_ENV)
    if not value:
        pytest.skip(f"{DATA_ROOT_ENV} is not set (no local assets, e.g. in CI)")
    data_root = Path(value)
    manifest = load_manifest(ROOT / MANIFEST_PATH)
    dataset = manifest.get(dataset_id)
    directory = data_root / dataset.path
    if not directory.is_dir():
        pytest.skip(f"{dataset_id} is not in {value}")
    cache = default_cache(
        data_root, dataset_id, dataset.sha256, MODEL_ID, manifest.get(MODEL_ID).sha256
    )
    if not cache.is_file():
        if importlib.util.find_spec("ultralytics") is None:
            pytest.skip(f"no cache {cache.name} and no detect group to make it")
        from agl_agent.node_done.__main__ import main

        main(["--dataset", dataset_id, "--manifest", str(ROOT / MANIFEST_PATH)])

    return load_labels(directory), read_cache(cache)


@pytest.fixture(scope="module")
def tune() -> tuple[NodeDoneLabels, list[Observed]]:
    return _load(DATASET)


def test_every_tune_node_and_the_v01_demo_clips_are_judged_right(
    tune: tuple[NodeDoneLabels, list[Observed]],
) -> None:
    labels, observed = tune
    results = run_all(labels, observed, NodeDoneParams())

    wrong = [
        (r.episode.episode, r.verdict.value) for r in results if r.verdict is not Verdict.RIGHT
    ]
    assert wrong == []
    names = {r.episode.episode for r in results}
    assert set(V01_DEMO) <= names
    for result in results:
        assert result.delay_s is not None
        assert 0.0 <= result.delay_s <= 1.5


def test_every_episode_of_the_second_tune_set_is_judged_right() -> None:
    """What `node_done_holdout_v2` got wrong before #106's stump and shift rules: s21-01 (the
    gathered node hidden by its tooltip, a live neighbour) and s21-10 (broken off, walked away)."""
    labels, observed = _load("node_done_tune_v2")
    results = run_all(labels, observed, NodeDoneParams())
    wrong = [(r.episode.episode, r.verdict.value) for r in results if not r.right]
    assert wrong == []
    assert len(results) == 21


def _gathering(observed: Observed) -> bool:
    return any(r.layer == GAME_LAYER and r.state == GATHERING for r in observed.snapshot.path)


def _pan(before: list[DetectedNode], now: list[DetectedNode]) -> tuple[float, float]:
    """How far the picture moved between two frames: the median way of a node to the nearest one
    of its kind, those that have one within 80 px."""
    ways: list[tuple[int, int]] = []
    for b in before:
        steps = [
            (n.box.center.x - b.box.center.x, n.box.center.y - b.box.center.y)
            for n in now
            if n.label == b.label
        ]
        if steps and math.hypot(*(way := min(steps, key=lambda s: math.hypot(*s)))) <= 80:
            ways.append(way)
    if not ways:
        return 0, 0
    return median(w[0] for w in ways), median(w[1] for w in ways)


def _with_neighbour(
    episode: Episode, observed: list[Observed], distance: float, turn: float
) -> list[Observed] | None:
    """The episode's frames up to 1.1 s after `done_frame`, with a made-up live node `distance`
    from the character, `turn` radians round from the gathered node. It is there from the first
    gathering frame and moves with the picture. None when it would overlap the gathered node."""
    frames = [
        o
        for o in observed
        if o.clip == episode.clip
        and episode.start_frame <= o.nodes.frame.frame_id <= episode.end_frame
    ]
    gathering = [o for o in frames if _gathering(o)]
    centres = [n.box.center for n in gathering[-1].nodes.nodes if n.label in LIVE_LABELS]
    gathered = min(centres, key=lambda c: math.hypot(c.x - PLAYER.x, c.y - PLAYER.y))
    angle = math.atan2(gathered.y - PLAYER.y, gathered.x - PLAYER.x) + turn
    x, y = PLAYER.x + distance * math.cos(angle), PLAYER.y + distance * math.sin(angle)
    if math.hypot(x - gathered.x, y - gathered.y) < 55:
        return None
    start = gathering[0].snapshot.ts.monotonic_ns
    done = next(o for o in frames if o.nodes.frame.frame_id == episode.done_frame)
    end = done.snapshot.ts.monotonic_ns + 1_100_000_000
    result: list[Observed] = []
    last: list[DetectedNode] = []
    for o in frames:
        if o.snapshot.ts.monotonic_ns > end:
            break
        nodes = o.nodes
        if o.snapshot.ts.monotonic_ns > done.snapshot.ts.monotonic_ns:
            dx, dy = _pan(last, list(nodes.nodes))
            x, y = x + dx, y + dy
        last = list(nodes.nodes)
        neighbour = DetectedNode(
            label=next(iter(LIVE_LABELS)),
            box=ClientBox(x1=x - 23, y1=y - 27, x2=x + 23, y2=y + 27),
            confidence=1.0,
        )
        if o.snapshot.ts.monotonic_ns >= start:
            others = (
                n
                for n in nodes.nodes
                if math.hypot(n.box.center.x - x, n.box.center.y - y) > SAME_PLACE_PX
            )
            nodes = nodes.model_copy(update={"nodes": (neighbour, *others)})
        result.append(Observed(clip=o.clip, snapshot=o.snapshot, nodes=nodes))
    return result


@pytest.mark.parametrize("distance", [80, 124, 160])  # node_done missed s19-01 at 124
def test_a_live_neighbour_does_not_hide_that_a_tune_node_is_used_up(
    tune: tuple[NodeDoneLabels, list[Observed]], distance: float
) -> None:
    labels, observed = tune
    wrong: list[tuple[str, float, str]] = []
    judged = 0
    for episode in labels.episodes:
        if episode.episode == HIDDEN:
            continue
        for turn in (1.2, 3.1, -1.2):
            frames = _with_neighbour(episode, observed, distance, turn)
            if frames is None:
                continue
            judged += 1
            result = run_episode(episode, "", frames, labels.intervals, NodeDoneParams())
            if result.verdict is not Verdict.RIGHT:
                wrong.append((episode.episode, turn, result.verdict.value))
    assert wrong == []
    assert judged >= 30
