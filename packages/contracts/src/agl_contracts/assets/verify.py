"""Check the files in the data directory against the manifest (ADR 0006, decision 4).

Only reads: nothing in the data directory is created, moved or changed.
"""

import fnmatch
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from agl_contracts.assets.manifest import (
    CompanionFile,
    Manifest,
    ModelAsset,
    TreeAsset,
    TreeEntry,
    load_listing,
)

_CHUNK = 1 << 20


class Problem(StrEnum):
    MISSING = "MISSING"
    SIZE_MISMATCH = "SIZE MISMATCH"
    SHA256_MISMATCH = "SHA256 MISMATCH"
    UNEXPECTED = "UNEXPECTED"
    WRONG_TYPE = "WRONG TYPE"


@dataclass(frozen=True)
class Finding:
    problem: Problem
    # Relative to the data directory, with forward slashes.
    path: str
    expected: str | None = None
    actual: str | None = None


@dataclass
class AssetReport:
    asset_id: str
    path: str
    findings: list[Finding] = field(default_factory=list[Finding])

    @property
    def ok(self) -> bool:
        return not self.findings


def hash_file(path: Path) -> TreeEntry:
    """Size and SHA-256 of one file; `TreeEntry.path` is the file name."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as file:
        while chunk := file.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    return TreeEntry(path.name, size, digest.hexdigest())


def _raise(error: OSError) -> None:
    raise error


def scan_tree(directory: Path, ignore: Iterable[str] = ()) -> list[TreeEntry]:
    """Every file under `directory` (relative paths, forward slashes), minus ignored ones.

    Raises `OSError` when part of the tree cannot be read: `Path.rglob` would silently skip an
    unreadable directory and make an incomplete scan look complete.
    """
    patterns = tuple(ignore)
    entries: list[TreeEntry] = []
    for folder, _, names in directory.walk(on_error=_raise):
        for name in names:
            path = folder / name
            relative = path.relative_to(directory).as_posix()
            if any(fnmatch.fnmatchcase(relative, pattern) for pattern in patterns):
                continue
            entry = hash_file(path)
            entries.append(TreeEntry(relative, entry.size, entry.sha256))
    return sorted(entries)


def _compare(expected: TreeEntry, actual: TreeEntry, path: str) -> Finding | None:
    if expected.size != actual.size:
        return Finding(Problem.SIZE_MISMATCH, path, str(expected.size), str(actual.size))
    if expected.sha256 != actual.sha256:
        return Finding(Problem.SHA256_MISMATCH, path, expected.sha256, actual.sha256)
    return None


def _verify_file(expected: ModelAsset | CompanionFile, data_root: Path) -> Finding | None:
    target = data_root / expected.path
    if not target.exists():
        return Finding(Problem.MISSING, expected.path)
    if not target.is_file():
        return Finding(Problem.WRONG_TYPE, expected.path, "file", "not a file")
    entry = TreeEntry(target.name, expected.size, expected.sha256)
    return _compare(entry, hash_file(target), expected.path)


def _verify_model(asset: ModelAsset, data_root: Path) -> list[Finding]:
    findings = [_verify_file(file, data_root) for file in (asset, *asset.companions)]
    return [finding for finding in findings if finding]


def _verify_tree(asset: TreeAsset, data_root: Path, repo_root: Path) -> list[Finding]:
    expected = {e.path: e for e in load_listing(asset, repo_root)}
    target = data_root / asset.path
    if not target.exists():
        return [Finding(Problem.MISSING, asset.path)]
    if not target.is_dir():
        return [Finding(Problem.WRONG_TYPE, asset.path, "directory", "not a directory")]
    actual = {e.path: e for e in scan_tree(target, asset.ignore)}
    findings: list[Finding] = []
    for relative in sorted(expected.keys() | actual.keys()):
        path = f"{asset.path}/{relative}"
        if relative not in actual:
            findings.append(Finding(Problem.MISSING, path))
        elif relative not in expected:
            findings.append(Finding(Problem.UNEXPECTED, path))
        elif finding := _compare(expected[relative], actual[relative], path):
            findings.append(finding)
    return findings


def verify_manifest(
    manifest: Manifest,
    data_root: Path,
    repo_root: Path,
    asset_ids: Iterable[str] | None = None,
) -> list[AssetReport]:
    """Check every asset (or the named ones) and report what is missing or different.

    Raises `KeyError` for an unknown id and `ManifestError` for a broken file list.
    """
    assets = (
        list(manifest.assets)
        if asset_ids is None
        else [manifest.get(asset_id) for asset_id in asset_ids]
    )
    reports: list[AssetReport] = []
    for asset in assets:
        report = AssetReport(asset.id, asset.path)
        if isinstance(asset, ModelAsset):
            report.findings = _verify_model(asset, data_root)
        else:
            report.findings = _verify_tree(asset, data_root, repo_root)
        reports.append(report)
    return reports
