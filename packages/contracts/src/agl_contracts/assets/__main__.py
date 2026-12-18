"""Command line for the asset manifest (Issue #8).

    uv run python -m agl_contracts.assets verify [--manifest assets/manifest.toml]
        [--data-root DIR] [--id ID ...]
    uv run python -m agl_contracts.assets describe PATH [--ignore PATTERN ...] [--list OUT.tsv]

`verify` exits with 0 when every asset matches, 1 when a file is missing or different, and 2 when
it cannot check at all (no data directory, unreadable or invalid manifest, unknown id).
`describe` prints the size and SHA-256 of a file, or the file count, size and tree hash of a
directory, to fill in a new manifest entry; `--list` also writes the directory's file list.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from agl_contracts.assets.manifest import (
    DATA_ROOT_ENV,
    MANIFEST_PATH,
    ManifestError,
    format_listing,
    load_manifest,
    parse_listing,
    repository_root,
    tree_hash,
)
from agl_contracts.assets.verify import hash_file, scan_tree, verify_manifest

EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_UNUSABLE = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_contracts.assets",
        description="Check local assets against the manifest (ADR 0006, Issue #8).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    verify = commands.add_parser("verify", help="check that every asset exists and matches")
    verify.add_argument(
        "--manifest",
        type=Path,
        default=Path(MANIFEST_PATH),
        help=f"manifest file (default: {MANIFEST_PATH}, relative to the current directory)",
    )
    verify.add_argument(
        "--data-root", type=Path, help=f"data directory (default: the {DATA_ROOT_ENV} variable)"
    )
    verify.add_argument(
        "--id", dest="ids", action="append", metavar="ID", help="check only this asset"
    )

    describe = commands.add_parser("describe", help="print size and hashes for a new entry")
    describe.add_argument("path", type=Path, help="a file or a directory")
    describe.add_argument(
        "--ignore", action="append", default=[], metavar="PATTERN", help="skip matching files"
    )
    describe.add_argument("--list", type=Path, metavar="OUT", help="write the file list here")
    return parser


def _verify(args: argparse.Namespace) -> int:
    manifest_path: Path = args.manifest
    data_root: Path | None = args.data_root
    if data_root is None:
        value = os.environ.get(DATA_ROOT_ENV)
        if not value:
            print(
                f"error: {DATA_ROOT_ENV} is not set; set it or pass --data-root",
                file=sys.stderr,
            )
            return EXIT_UNUSABLE
        data_root = Path(value)
    if not data_root.is_dir():
        print(f"error: data directory {data_root} does not exist", file=sys.stderr)
        return EXIT_UNUSABLE
    try:
        manifest = load_manifest(manifest_path)
    except (OSError, UnicodeDecodeError) as exc:
        print(f"error: cannot read the manifest {manifest_path}: {exc}", file=sys.stderr)
        return EXIT_UNUSABLE
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_UNUSABLE
    try:
        reports = verify_manifest(manifest, data_root, repository_root(manifest_path), args.ids)
    except OSError as exc:
        print(f"error: cannot read a file in the data directory: {exc}", file=sys.stderr)
        return EXIT_UNUSABLE
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_UNUSABLE
    except KeyError as exc:
        print(f"error: no asset with id {exc}", file=sys.stderr)
        return EXIT_UNUSABLE

    print(f"data root: {data_root}")
    for report in reports:
        print(f"{'OK' if report.ok else 'FAIL':<5} {report.asset_id}  ({report.path})")
        for finding in report.findings:
            print(f"      {finding.problem:<16} {finding.path}")
            if finding.expected is not None:
                print(f"      {'':<16}   expected {finding.expected}")
                print(f"      {'':<16}   actual   {finding.actual}")
    failed = sum(not report.ok for report in reports)
    print(f"{len(reports)} asset(s) checked, {failed} failed")
    return EXIT_MISMATCH if failed else EXIT_OK


def _describe(args: argparse.Namespace) -> int:
    path: Path = args.path
    if path.is_file():
        entry = hash_file(path)
        print(f"size = {entry.size}")
        print(f'sha256 = "{entry.sha256}"')
        return EXIT_OK
    if not path.is_dir():
        print(f"error: {path} does not exist", file=sys.stderr)
        return EXIT_UNUSABLE
    try:
        entries = scan_tree(path, args.ignore)
    except OSError as exc:
        print(f"error: cannot read {exc.filename}: {exc.strerror}", file=sys.stderr)
        return EXIT_UNUSABLE
    listing = format_listing(entries)
    try:
        # The listing must survive the reader's rules, or verify could never use it.
        parse_listing(listing, source=str(path))
    except ManifestError as exc:
        print(f"error: a file name cannot be registered: {exc}", file=sys.stderr)
        return EXIT_UNUSABLE
    print(f"files = {len(entries)}")
    print(f"size = {sum(e.size for e in entries)}")
    print(f'sha256 = "{tree_hash(entries)}"')
    if args.list is not None:
        out: Path = args.list
        out.write_bytes(listing.encode("utf-8"))
        print(f"file list written to {out}")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "verify":
        return _verify(args)
    return _describe(args)


if __name__ == "__main__":
    sys.exit(main())
