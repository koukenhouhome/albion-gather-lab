"""Benchmark helpers and one benchmark run against a fake frame source."""

import json
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

from agl_contracts import ClientGeometry, ScreenPoint, SessionClock
from agl_io import bench
from agl_io.testing import FakeFrameSource, FakeSystem, FakeWindow, gradient
from agl_io.window import Rect


def test_percentiles_in_milliseconds() -> None:
    result = bench.percentiles_ms([1_000_000 * v for v in range(1, 101)])

    assert result is not None
    assert (result["min"], result["max"]) == (1.0, 100.0)
    assert result["p50"] == pytest.approx(50.5)
    assert bench.percentiles_ms([]) is None


def test_default_output_dir_is_under_the_data_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(bench.DATA_ROOT_ENV, str(tmp_path))

    out = bench.default_output_dir("wgc", "steady", datetime(2026, 12, 10, 9, 8, 7))

    assert out == tmp_path / "benchmarks" / "capture" / "20261210-090807-wgc-steady"


def test_default_output_dir_needs_the_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(bench.DATA_ROOT_ENV, raising=False)

    with pytest.raises(RuntimeError, match=bench.DATA_ROOT_ENV):
        bench.default_output_dir("wgc", "steady")


def test_run_capture_records_frames_and_writes_a_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    geometry = ClientGeometry(origin=ScreenPoint(x=0, y=0), width=8, height=6, dpi=96)
    source = FakeFrameSource(SessionClock())

    def open_fake(*_args: object, **_kwargs: object) -> FakeFrameSource:
        return source

    monkeypatch.setattr(bench, "open_frame_source", open_fake)
    system = FakeSystem(windows={1: FakeWindow(pid=1, client=Rect(0, 0, 8, 6))})

    def produce() -> None:
        deadline = time.monotonic() + 5
        while not source.started:
            if time.monotonic() > deadline:
                return
            time.sleep(0.001)
        for _ in range(20):
            source.push(gradient(6, 8), geometry, present_ns=time.monotonic_ns())
            time.sleep(0.005)

    producer = threading.Thread(target=produce)
    producer.start()
    run = bench.run_capture("wgc", 1, system, 0.5, tmp_path / "run", label="test", log=print)
    producer.join(timeout=5)

    assert run.frames + run.skipped_by_consumer == run.published == 20
    assert run.fps > 0
    summary = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
    assert summary["kind"] == "capture"
    assert summary["window_before"]["geometry"]["width"] == 8
    rows = (tmp_path / "run" / "frames.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == run.frames + 1
    assert (tmp_path / "run" / "first.png").exists()
    assert (tmp_path / "run" / "last.png").exists()
