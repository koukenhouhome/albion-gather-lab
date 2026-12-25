"""Asset manifest and its check against the local data directory (ADR 0006, Issue #8).

    uv run python -m agl_contracts.assets verify
    uv run python -m agl_contracts.assets describe <path> [--list <file.tsv>]

Uses only the standard library (hashlib, tomllib) besides Pydantic, so it stays in the contracts
layer (ADR 0002). The format is described in `assets/README.md`.
"""

from agl_contracts.assets.manifest import (
    DATA_ROOT_ENV,
    MANIFEST_PATH,
    MANIFEST_SCHEMA_VERSION,
    Asset,
    AssetKind,
    AssetSource,
    CompanionFile,
    DatasetAsset,
    DatasetPurpose,
    Manifest,
    ManifestError,
    ModelAsset,
    RecordingAsset,
    TreeAsset,
    TreeEntry,
    format_listing,
    load_listing,
    load_manifest,
    parse_listing,
    parse_manifest,
    repository_root,
    tree_hash,
)
from agl_contracts.assets.verify import (
    AssetReport,
    Finding,
    Problem,
    hash_file,
    scan_tree,
    verify_manifest,
)

__all__ = [
    "DATA_ROOT_ENV",
    "MANIFEST_PATH",
    "MANIFEST_SCHEMA_VERSION",
    "Asset",
    "AssetKind",
    "AssetReport",
    "AssetSource",
    "CompanionFile",
    "DatasetAsset",
    "DatasetPurpose",
    "Finding",
    "Manifest",
    "ManifestError",
    "ModelAsset",
    "Problem",
    "RecordingAsset",
    "TreeAsset",
    "TreeEntry",
    "format_listing",
    "hash_file",
    "load_listing",
    "load_manifest",
    "parse_listing",
    "parse_manifest",
    "repository_root",
    "scan_tree",
    "tree_hash",
    "verify_manifest",
]
