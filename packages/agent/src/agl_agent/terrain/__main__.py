"""Score the terrain map on the labelled frames (Issue #166).

    uv run python -m agl_agent.terrain --group tuned_113
        [--labels packages/agent/tests/data/terrain_labels.csv] [--data-root DIR]

Run from the repository root; reads the recordings in `AGL_DATA_ROOT` and writes nothing. The
group `tuned_113` was used to choose the method and its settings. `holdout_166` was labelled
before anything was computed on it and scored once (docs/trials/2026-12-25-obstacle-parallax.md);
it must not be used for tuning, and after a change it is no longer an independent test.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from agl_agent.terrain.evaluate import Score, format_score, load_labels, score_frame

LABELS = Path("packages/agent/tests/data/terrain_labels.csv")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m agl_agent.terrain")
    parser.add_argument("--group", required=True)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("AGL_DATA_ROOT"))
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("set AGL_DATA_ROOT or pass --data-root")
    rows = [row for row in load_labels(args.labels) if row.group == args.group]
    if not rows:
        parser.error(f"no frames of group {args.group!r} in {args.labels}")
    total = Score()
    for row in rows:
        score = score_frame(row, args.data_root)
        total += score
        for line in format_score("/".join(row.picture.split("/")[-2:]), score):
            print(line, flush=True)
    for line in format_score(f"ALL {len(rows)} frames of {args.group}", total):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
