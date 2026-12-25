"""Read the labelled target names with the real recogniser and time it (Issue #136).

    uv run --group ocr python -m agl_agent.ocr [--dataset target_names_v1] [--runs 200]
        [--data-root DIR] [--manifest assets/manifest.toml]

Run from the repository root. Checks the model and the dataset against the asset manifest first.
The names were used to choose the model and the picture's preparation, so the result says that
the live path still works as measured, not how it does on names it has not seen.

Exit codes: 0 when every picture is read right; 1 when one is not; 2 when it cannot run (no data,
assets differ from the manifest, the `ocr` group is not installed).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from agl_agent.nodes.compare import format_latency, summarise_latency
from agl_agent.ocr.evaluate import NameDatasetError, format_scores, load_names, score
from agl_agent.ocr.ppocr import OcrGroupMissingError, OcrModelError, load_recognizer
from agl_contracts.assets import (
    DATA_ROOT_ENV,
    MANIFEST_PATH,
    ManifestError,
    load_manifest,
    repository_root,
    verify_manifest,
)

DATASET_ID = "target_names_v1"
WARMUP_RUNS = 10

EXIT_OK = 0
EXIT_MISREAD = 1
EXIT_UNUSABLE = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_agent.ocr",
        description="Read the labelled target names with the real recogniser and time it.",
    )
    parser.add_argument("--dataset", metavar="ID", default=DATASET_ID)
    parser.add_argument("--runs", type=int, default=200, help="timed runs (default: 200)")
    parser.add_argument("--data-root", type=Path, help=f"default: ${DATA_ROOT_ENV}")
    parser.add_argument("--manifest", type=Path, default=Path(MANIFEST_PATH))
    return parser


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return EXIT_UNUSABLE


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.runs < 1:
        return _error("--runs must be at least 1")
    data_root: Path | None = args.data_root
    if data_root is None:
        value = os.environ.get(DATA_ROOT_ENV)
        if not value:
            return _error(f"{DATA_ROOT_ENV} is not set; set it or pass --data-root")
        data_root = Path(value)
    manifest_path: Path = args.manifest
    dataset_id: str = args.dataset
    try:
        manifest = load_manifest(manifest_path)
        dataset = manifest.get(dataset_id)
        (report,) = verify_manifest(
            manifest, data_root, repository_root(manifest_path), [dataset_id]
        )
        if not report.ok:
            return _error(f"{dataset_id} differs from the manifest; run: npm run assets:verify")
        names = load_names(data_root / dataset.path)
        start = time.perf_counter()
        recognizer = load_recognizer(data_root, manifest_path)
        load_s = time.perf_counter() - start
    except (OSError, KeyError, ManifestError, NameDatasetError) as error:
        return _error(str(error))
    except (OcrGroupMissingError, OcrModelError) as error:
        return _error(str(error))

    print(f"{recognizer.model} {recognizer.model_version}, checked and loaded in {load_s:.1f} s")
    scores = score(recognizer, names)
    print(format_scores(scores))

    pictures = [name.cut() for name in names]
    times_ms: list[float] = []
    for run in range(WARMUP_RUNS + args.runs):
        start = time.perf_counter()
        recognizer.recognize(pictures[run % len(pictures)])
        if run >= WARMUP_RUNS:
            times_ms.append((time.perf_counter() - start) * 1e3)
    print(format_latency("recognize", summarise_latency(times_ms)))
    return EXIT_OK if all(item.right == item.pictures for item in scores) else EXIT_MISREAD


if __name__ == "__main__":
    # The names are Chinese; a redirected Windows console would otherwise fail to encode them.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    raise SystemExit(main())
