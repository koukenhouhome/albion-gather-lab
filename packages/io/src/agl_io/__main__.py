"""Command line: probe the game window and run the capture benchmark (Issue #5).

    uv run python -m agl_io probe
    uv run python -m agl_io bench --backend wgc --seconds 300 --label steady
    uv run python -m agl_io latency --backend dxcam --flips 120

This only observes: it never sends mouse or keyboard input (ADR 0004).
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import cast

from agl_io.bench import default_output_dir, run_capture, run_marker_latency
from agl_io.capture import BACKENDS, Backend
from agl_io.window import ALBION_EXE, GameProbe, default_system, probe_game


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_io",
        description="Probe the game window and run the capture benchmark (Issue #5).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    probe = commands.add_parser("probe", help="find the game window and print its state")
    probe.add_argument("--exe", default=ALBION_EXE, help=f"process image name ({ALBION_EXE})")

    bench = commands.add_parser("bench", help="capture the game window and record every frame")
    bench.add_argument("--backend", choices=BACKENDS, required=True)
    bench.add_argument("--seconds", type=float, required=True)
    bench.add_argument("--label", required=True, help="scenario, e.g. steady, occluded, cursor")
    bench.add_argument("--cursor", action="store_true", help="ask WGC to draw the pointer")
    bench.add_argument("--exe", default=ALBION_EXE)
    bench.add_argument("--out", type=Path, help="output directory (default under AGL_DATA_ROOT)")

    latency = commands.add_parser("latency", help="end-to-end latency with a marker window")
    latency.add_argument("--backend", choices=BACKENDS, required=True)
    latency.add_argument("--flips", type=int, default=120)
    latency.add_argument("--exe", default=ALBION_EXE, help="put the marker on this game's monitor")
    latency.add_argument("--out", type=Path, help="output directory (default under AGL_DATA_ROOT)")
    return parser


def _probe_json(probe: GameProbe) -> str:
    window = probe.window
    data: dict[str, object] = {"running": probe.running, "window": None}
    if window is not None:
        data["window"] = {
            **{k: v for k, v in asdict(window).items() if k != "geometry"},
            "hwnd": f"{window.hwnd:#x}",
            "geometry": None if window.geometry is None else window.geometry.model_dump(),
            "scale": window.scale,
        }
    return json.dumps(data, indent=2, ensure_ascii=False)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    system = default_system()  # first: makes the process Per-Monitor DPI Aware V2
    command = cast(str, args.command)
    probe = probe_game(system, cast(str, args.exe))
    if command == "latency":
        backend = cast(Backend, args.backend)
        out = cast(Path | None, args.out) or default_output_dir(backend, "marker")
        # Same monitor as the game when it runs: refresh rate is part of the latency.
        monitor = None if probe.window is None else system.monitor(probe.window.hwnd)
        at = (200, 200) if monitor is None else (monitor.rect.left + 100, monitor.rect.top + 100)
        run = run_marker_latency(backend, system, cast(int, args.flips), out, at=at)
        print(json.dumps(asdict(run), indent=2))
        print(f"raw data: {out}")
        return 0

    if command == "probe":
        print(_probe_json(probe))
        return 0 if probe.window is not None else 1

    if probe.window is None:
        print(_probe_json(probe), file=sys.stderr)
        print("the game window was not found", file=sys.stderr)
        return 1
    backend = cast(Backend, args.backend)
    if backend != "wgc" and cast(bool, args.cursor):
        print("--cursor applies to wgc only; DXGI never captures the pointer", file=sys.stderr)
        return 2
    label = cast(str, args.label)
    out = cast(Path | None, args.out) or default_output_dir(backend, label)
    run = run_capture(
        backend,
        probe.window.hwnd,
        system,
        cast(float, args.seconds),
        out,
        label=label,
        capture_cursor=cast(bool, args.cursor),
    )
    print(json.dumps(asdict(run), indent=2))
    print(f"raw data: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
