"""Issue #25: change measures, the read-only sampler and the offline report."""

import csv
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from agl_contracts import ClientPoint
from agl_io.capture import Pixels
from agl_io.framereport import (
    Labels,
    SampledFrame,
    Span,
    pair_samples,
    parse_labels,
    run_report,
    summarize,
)
from agl_io.framesample import run_sampling
from agl_io.input.frames import CHANGE_MEASURES, ChangeMeasure, region_change
from agl_io.testing import GEOMETRY, FakeFrameSource, make_frame

P = ClientPoint(x=400, y=300)


def scene(seed: int = 0) -> Pixels:
    """A textured, game-like picture with grey levels well inside 0-255."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(GEOMETRY.height, GEOMETRY.width), dtype=np.uint8)
    smooth = np.asarray(cv2.GaussianBlur(base.astype(np.float32), (0, 0), 3), dtype=np.float32)
    smooth = 60 + (smooth - smooth.min()) / (smooth.max() - smooth.min()) * 120
    pixels = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    pixels[..., :3] = smooth.astype(np.uint8)[..., None]
    pixels[..., 3] = 255
    return pixels


def change(before: Pixels, after: Pixels, measure: ChangeMeasure) -> float:
    return region_change(
        make_frame(1, 0, GEOMETRY, before), make_frame(2, 0, GEOMETRY, after), P, 48, measure
    )


@pytest.mark.parametrize("measure", CHANGE_MEASURES)
def test_identical_frames_do_not_change(measure: ChangeMeasure) -> None:
    picture = scene()
    assert change(picture, picture, measure) == pytest.approx(0, abs=1e-4)


def test_grey_mad_sees_a_global_brightening_and_the_offset_measures_do_not() -> None:
    before = scene()
    after = before.copy()
    after[..., :3] += 30  # lighting: the whole frame 30 levels brighter

    assert change(before, after, "grey_mad") == pytest.approx(30, abs=0.5)
    assert change(before, after, "global_offset_mad") < 0.5
    assert change(before, after, "local_offset_mad") < 0.5
    assert change(before, after, "edge_mad") < 0.5
    assert change(before, after, "ssim") < 0.05


@pytest.mark.parametrize("measure", CHANGE_MEASURES)
def test_a_different_picture_at_the_target_is_a_large_change(measure: ChangeMeasure) -> None:
    before = scene(0)
    after = before.copy()
    other = scene(1)
    after[P.y - 24 : P.y + 24, P.x - 24 : P.x + 24] = other[0:48, 0:48]  # something else there

    unchanged = change(before, before, measure)
    occluded = change(before, after, measure)

    assert occluded > unchanged + {"ssim": 0.3}.get(measure, 5.0)


# --- labels and pairing ------------------------------------------------------------------------

LABELS = Labels(
    points={"ore": ClientPoint(x=10, y=10), "ground": ClientPoint(x=30, y=30)},
    altered=(Span("ore", 10.0, float("inf"), "gathered"),),
    margin_s=1.0,
)


def test_state_is_skipped_near_boundaries() -> None:
    assert LABELS.state("ore", 5.0) == -1
    assert LABELS.state("ore", 9.5) is None
    assert LABELS.state("ore", 12.0) == 0
    assert LABELS.state("ground", 12.0) == -1


def sampled(t: float, ore: float, ground: float = 0.0) -> SampledFrame:
    return SampledFrame(
        t_s=t,
        file=f"{t:g}.png",
        mean=0.0,
        crops={
            "ore": np.full((4, 4), ore, dtype=np.float32),
            "ground": np.full((4, 4), ground, dtype=np.float32),
        },
    )


def test_pairs_crossing_a_change_are_positives_and_others_negatives() -> None:
    frames = [sampled(float(t), ore=100.0 if t < 10 else 20.0) for t in range(0, 16)]

    samples = pair_samples("s", frames, LABELS, intervals=[3.0], measures=["grey_mad"])

    # ore is normal up to 9 s, unknown at 10 s (within the margin), gathered from 11 s on.
    ore = {(s.before, s.after): s.changed for s in samples if s.point == "ore"}
    assert ore == {
        **{(f"{t}.png", f"{t + 3}.png"): False for t in range(0, 7)},
        ("8.png", "11.png"): True,
        ("9.png", "12.png"): True,
    }
    assert all(s.scores["grey_mad"] == 0 for s in samples if s.point == "ground")


def test_summary_finds_a_threshold_between_negatives_and_positives() -> None:
    frames = [sampled(float(t), ore=100.0 if t < 10 else 20.0) for t in range(0, 30)]
    samples = pair_samples("s", frames, LABELS, intervals=[1.0, 5.0], measures=["grey_mad"])

    (report,) = summarize(samples, ["grey_mad"])

    assert report.positives > 0
    assert report.negatives > 0
    assert report.weakest_positive == pytest.approx(80)
    assert report.meets_criteria
    assert report.suggested_threshold == pytest.approx(40)
    assert report.false_refusals_at_zero_miss["all"] == 0


def test_labels_parse_and_reject_unknown_points() -> None:
    labels = parse_labels(
        '{"points": {"ore": [1, 2]}, "altered": [{"point": "ore", "from_s": 3, "to_s": null}],'
        ' "exclude": [{"from_s": 0, "to_s": 1, "why": "alt-tab"}]}'
    )
    assert labels.points["ore"] == ClientPoint(x=1, y=2)
    assert labels.altered[0].to_s == float("inf")
    assert labels.exclude[0].what == "alt-tab"
    with pytest.raises(ValueError, match="unknown points"):
        parse_labels('{"points": {}, "altered": [{"point": "x", "from_s": 0}]}')


# --- sampler -------------------------------------------------------------------------------------


def test_sampler_saves_frames_and_indexes_them(tmp_path: Path) -> None:
    source = FakeFrameSource()
    source.push(scene()[..., :4].copy(), GEOMETRY)
    out = tmp_path / "run"

    run = run_sampling(source, 0.03, 0.01, out, label="t", log=lambda _: None)

    assert run.saved == 4
    assert run.skipped_stale == 0
    with (out / "frames.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [r["file"] for r in rows] == [f"frames/{i:06d}.png" for i in range(4)]
    with (out / "index.csv").open(encoding="utf-8", newline="") as file:
        index = {r["path"]: r for r in csv.DictReader(file)}
    assert set(index) == {*(r["file"] for r in rows), "frames.csv", "summary.json"}
    png = out / rows[0]["file"]
    assert index[rows[0]["file"]]["sha256"] == hashlib.sha256(png.read_bytes()).hexdigest()


def test_sampler_skips_stale_frames(tmp_path: Path) -> None:
    source = FakeFrameSource()
    source.push(scene(), GEOMETRY)

    run = run_sampling(
        source,
        2.0,
        1.0,
        tmp_path / "run",
        label="t",
        sleep=lambda _: None,
        monotonic=lambda: time.monotonic() + 5.0,  # every frame looks 5 s old
        log=lambda _: None,
    )

    assert run.saved == 0
    assert run.skipped_stale == 3


def test_report_reads_sampled_sessions(tmp_path: Path) -> None:
    out = tmp_path / "run"
    (out / "frames").mkdir(parents=True)
    rows = ["index,frame_id,t_s,monotonic_ns,file"]
    for i in range(4):
        cv2.imwrite(str(out / f"frames/{i:06d}.png"), scene()[..., :3])
        rows.append(f"{i},{i},{float(i)},{i},frames/{i:06d}.png")
    (out / "frames.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (out / "labels.json").write_text(
        '{"points": {"a": [100, 100]}, "altered": []}', encoding="utf-8"
    )

    reports, samples = run_report([out], tmp_path / "report.json", intervals=[1.0, 3.0])

    assert len(samples) == 4  # three 1 s pairs and one 3 s pair
    assert all(not s.changed for s in samples)
    assert all(s.scores["grey_mad"] == 0 for s in samples)
    assert {r.measure for r in reports} == set(CHANGE_MEASURES)
    assert (tmp_path / "report.json").is_file()
