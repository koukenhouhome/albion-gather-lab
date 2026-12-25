"""Play the labelled lines to the zone reader and compare what it says (Issue #92).

    uv run python -m agl_agent.zone                              # the zones known from the start
    uv run --group ocr python -m agl_agent.zone --from-nothing   # learn every zone by reading it
        [--dataset zone_lines_v1] [--data-root DIR] [--manifest assets/manifest.toml]

Run from the repository root. Checks the dataset (and the text recogniser's model) against the
asset manifest first. The lines were used to choose the method and its thresholds, so the result
says that the reader still works as measured, not how it does on zones it has not seen.

Exit codes: 0 when no look gives a wrong zone or tier and the line is found exactly where it is; 1
otherwise; 2 when it cannot run (no data, assets differ from the manifest, no `ocr` group).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from agl_agent.ocr import OcrGroupMissingError, OcrModelError, load_recognizer
from agl_agent.zone.evaluate import ZoneDatasetError, format_scores, load_sheets, play
from agl_agent.zone.reader import RecognizerFactory
from agl_contracts.assets import (
    DATA_ROOT_ENV,
    MANIFEST_PATH,
    ManifestError,
    load_manifest,
    repository_root,
    verify_manifest,
)

DATASET_ID = "zone_lines_v1"

EXIT_OK = 0
EXIT_MISREAD = 1
EXIT_UNUSABLE = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_agent.zone",
        description="Play the labelled lines to the zone reader and compare what it says.",
    )
    parser.add_argument("--dataset", metavar="ID", default=DATASET_ID)
    parser.add_argument(
        "--from-nothing", action="store_true", help="start each sheet without any known zone"
    )
    parser.add_argument("--data-root", type=Path, help=f"default: ${DATA_ROOT_ENV}")
    parser.add_argument("--manifest", type=Path, default=Path(MANIFEST_PATH))
    return parser


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return EXIT_UNUSABLE


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    data_root: Path | None = args.data_root
    if data_root is None:
        value = os.environ.get(DATA_ROOT_ENV)
        if not value:
            return _error(f"{DATA_ROOT_ENV} is not set; set it or pass --data-root")
        data_root = Path(value)
    manifest_path: Path = args.manifest
    dataset_id: str = args.dataset
    from_nothing: bool = args.from_nothing
    recognizer: RecognizerFactory | None = None
    try:
        manifest = load_manifest(manifest_path)
        dataset = manifest.get(dataset_id)
        (report,) = verify_manifest(
            manifest, data_root, repository_root(manifest_path), [dataset_id]
        )
        if not report.ok:
            return _error(f"{dataset_id} differs from the manifest; run: npm run assets:verify")
        sheets = load_sheets(data_root / dataset.path)
        if from_nothing:
            loaded = load_recognizer(data_root, manifest_path)
            recognizer = lambda: loaded  # noqa: E731
    except (OSError, KeyError, ManifestError, ZoneDatasetError) as error:
        return _error(str(error))
    except (OcrGroupMissingError, OcrModelError) as error:
        return _error(str(error))

    scores = [play(sheet, recognizer, from_nothing=from_nothing) for sheet in sheets]
    print(format_scores(scores))
    clean = all(not (s.wrong or s.found_wrongly or s.tier_wrong) for s in scores)
    return EXIT_OK if clean else EXIT_MISREAD


if __name__ == "__main__":
    raise SystemExit(main())
