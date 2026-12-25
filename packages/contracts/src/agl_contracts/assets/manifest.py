"""The asset manifest: which model weights, datasets and recordings exist, and their fingerprints.

ADR 0006 keeps the assets themselves in the local data directory named by `AGL_DATA_ROOT`; the
repository holds only this manifest (`assets/manifest.toml`) and the model cards. The format is
described in `assets/README.md`.

Two kinds of relative path appear in a manifest, and neither may be absolute (ADR 0008):

- `path`: the asset's location relative to `AGL_DATA_ROOT`;
- `model_card` and `file_list`: files in the repository, relative to the repository root.

Paths always use forward slashes, so the same manifest works on Windows, macOS and CI.
"""

import fnmatch
import hashlib
import json
import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, ValidationError, field_validator, model_validator

from agl_contracts._model import ContractModel, Identifier, NonNegativeInt

MANIFEST_SCHEMA_VERSION = 1
# Where the manifest lives in the repository; the repository root is two levels above it.
MANIFEST_PATH = PurePosixPath("assets/manifest.toml")
DATA_ROOT_ENV = "AGL_DATA_ROOT"
# Bounded so int() never meets Python's limit on digits; 20 digits exceed any real file size.
_SIZE = re.compile(r"[0-9]{1,20}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ManifestError(ValueError):
    """The manifest or one of its file lists is malformed or inconsistent."""


def _check_relative_path(value: str) -> str:
    if not value:
        raise ValueError("path must not be empty")
    if "\\" in value:
        raise ValueError(f"use forward slashes, not backslashes: {value!r}")
    if (
        value.startswith(("/", "~"))
        or PureWindowsPath(value).drive
        or PurePosixPath(value).is_absolute()
        or ":" in value
    ):
        raise ValueError(f"absolute paths are not allowed (ADR 0006, ADR 0008): {value!r}")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError(f"path must not contain empty, '.' or '..' segments: {value!r}")
    return value


type RelativePath = Annotated[str, AfterValidator(_check_relative_path)]
type Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type GitCommit = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
type AssetId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")]


class AssetKind(StrEnum):
    MODEL = "model"
    DATASET = "dataset"
    RECORDING = "recording"


class DatasetPurpose(StrEnum):
    """What a dataset may be used for. A holdout test set must never train a registered model."""

    TRAINING = "training"
    HOLDOUT_TEST = "holdout_test"


class AssetSource(ContractModel):
    """Where an asset was copied from, e.g. the frozen old repository (Issue #9)."""

    repository: Identifier
    path: RelativePath
    # The repository's commit when the asset was copied.
    commit: GitCommit
    # Whether Git tracked the source at that commit; untracked files existed only on that disk.
    tracked: bool


class _AssetBase(ContractModel):
    id: AssetId
    description: Identifier
    path: RelativePath
    # Bytes: the file's size, or the sum of the file sizes of a directory asset.
    size: NonNegativeInt
    # A file's SHA-256, or a directory asset's tree hash (see `tree_hash`).
    sha256: Sha256
    source: AssetSource | None = None
    # How the copy in the data directory differs from the source, one sentence each.
    changes: tuple[Identifier, ...] = ()


class CompanionFile(ContractModel):
    """A file a model cannot run without, e.g. a text recogniser's character table (#136)."""

    path: RelativePath
    size: NonNegativeInt
    sha256: Sha256


class ModelAsset(_AssetBase):
    """A single weights file. Every registered model has a model card (ADR 0006)."""

    kind: Literal[AssetKind.MODEL]
    model_card: RelativePath
    # Checked together with the weights; `size` and `sha256` above are the weights' alone.
    companions: tuple[CompanionFile, ...] = ()
    # Ids of the datasets in this manifest that trained or validated the model.
    trained_on: tuple[AssetId, ...] = ()


class _TreeAssetBase(_AssetBase):
    """A directory of files, listed one by one in `file_list` (a repository file)."""

    files: NonNegativeInt
    file_list: RelativePath
    # fnmatch patterns (on data-root-free relative paths, `*` also matches `/`) for files that
    # tools may create inside the directory and that are not part of the asset.
    ignore: tuple[Identifier, ...] = ()


class DatasetAsset(_TreeAssetBase):
    kind: Literal[AssetKind.DATASET]
    purpose: DatasetPurpose


class RecordingAsset(_TreeAssetBase):
    kind: Literal[AssetKind.RECORDING]


type TreeAsset = DatasetAsset | RecordingAsset
type Asset = Annotated[ModelAsset | DatasetAsset | RecordingAsset, Field(discriminator="kind")]


def _paths(asset: Asset) -> tuple[str, ...]:
    """Everything the asset occupies in the data directory."""
    if isinstance(asset, ModelAsset):
        return (asset.path, *(companion.path for companion in asset.companions))
    return (asset.path,)


def _overlaps(a: str, b: str) -> bool:
    # Case-insensitive: the data directory may be on a Windows or macOS file system.
    a, b = a.casefold(), b.casefold()
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


class Manifest(ContractModel):
    schema_version: Literal[1]
    assets: tuple[Asset, ...]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _schema_version_is_an_integer(cls, value: object) -> object:
        # Literal validation alone accepts values equal to 1, such as true and 1.0.
        if type(value) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        by_id: dict[str, Asset] = {}
        for asset in self.assets:
            if asset.id in by_id:
                raise ValueError(f"duplicate asset id {asset.id!r}")
            own = _paths(asset)
            if any(_overlaps(a, b) for i, a in enumerate(own) for b in own[i + 1 :]):
                raise ValueError(f"model {asset.id!r}: its files overlap on disk")
            for other in by_id.values():
                if any(_overlaps(a, b) for a in own for b in _paths(other)):
                    raise ValueError(f"assets {other.id!r} and {asset.id!r} overlap on disk")
            by_id[asset.id] = asset
        for asset in self.assets:
            if not isinstance(asset, ModelAsset):
                continue
            for dataset_id in asset.trained_on:
                dataset = by_id.get(dataset_id)
                if not isinstance(dataset, DatasetAsset):
                    raise ValueError(
                        f"model {asset.id!r}: trained_on names {dataset_id!r}, "
                        "which is not a dataset in this manifest"
                    )
                if dataset.purpose is DatasetPurpose.HOLDOUT_TEST:
                    raise ValueError(
                        f"model {asset.id!r} is trained on holdout test set {dataset_id!r}"
                    )
        return self

    def get(self, asset_id: str) -> Asset:
        for asset in self.assets:
            if asset.id == asset_id:
                return asset
        raise KeyError(asset_id)


def parse_manifest(text: str) -> Manifest:
    """Parse and validate manifest TOML."""
    try:
        data = tomllib.loads(text)
        # Through JSON so strict mode sees arrays as tuples, as it does for every JSON contract.
        return Manifest.model_validate_json(json.dumps(data))
    except (tomllib.TOMLDecodeError, TypeError, ValidationError) as exc:
        raise ManifestError(f"invalid manifest: {exc}") from exc


def load_manifest(path: Path) -> Manifest:
    return parse_manifest(path.read_text(encoding="utf-8"))


def repository_root(manifest_path: Path) -> Path:
    """The repository root that `model_card` and `file_list` are relative to."""
    return manifest_path.resolve().parents[len(MANIFEST_PATH.parts) - 1]


# --- Directory listings and tree hashes -------------------------------------------------------


@dataclass(frozen=True, order=True)
class TreeEntry:
    """One file of a directory asset: path relative to the asset directory, size, SHA-256."""

    path: str
    size: int
    sha256: str


def format_listing(entries: Iterable[TreeEntry]) -> str:
    """The canonical listing: one `path<TAB>size<TAB>sha256` line per file, sorted by path."""
    return "".join(f"{e.path}\t{e.size}\t{e.sha256}\n" for e in sorted(entries))


def tree_hash(entries: Iterable[TreeEntry]) -> str:
    """SHA-256 of the canonical listing: changes when any file is added, removed or edited."""
    return hashlib.sha256(format_listing(entries).encode("utf-8")).hexdigest()


def parse_listing(text: str, *, source: str = "listing") -> list[TreeEntry]:
    """Parse a canonical listing; anything not in canonical form is an error."""
    entries: list[TreeEntry] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        fields = line.split("\t")
        if len(fields) != 3:
            raise ManifestError(f"{source}:{line_no}: expected path, size and sha256")
        path, size, sha256 = fields
        try:
            _check_relative_path(path)
        except ValueError as exc:
            raise ManifestError(f"{source}:{line_no}: {exc}") from exc
        if not _SIZE.fullmatch(size) or not _SHA256.fullmatch(sha256):
            raise ManifestError(f"{source}:{line_no}: bad size or sha256")
        entries.append(TreeEntry(path, int(size), sha256))
    if format_listing(entries) != text:
        raise ManifestError(f"{source}: not in canonical form (sorted, unique, LF line ends)")
    if len({e.path for e in entries}) != len(entries):
        raise ManifestError(f"{source}: duplicate paths")
    return entries


def load_listing(asset: TreeAsset, repo_root: Path) -> list[TreeEntry]:
    """Read an asset's file list from the repository and check it against the manifest entry."""
    path = repo_root / asset.file_list
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ManifestError(f"{asset.id}: cannot read file list {asset.file_list}: {exc}") from exc
    entries = parse_listing(text, source=asset.file_list)
    for entry in entries:
        if any(fnmatch.fnmatchcase(entry.path, pattern) for pattern in asset.ignore):
            raise ManifestError(f"{asset.id}: file list contains ignored file {entry.path}")
    if len(entries) != asset.files:
        raise ManifestError(
            f"{asset.id}: file list has {len(entries)} files, manifest {asset.files}"
        )
    if sum(e.size for e in entries) != asset.size:
        raise ManifestError(f"{asset.id}: file list sizes do not add up to the manifest size")
    if tree_hash(entries) != asset.sha256:
        raise ManifestError(f"{asset.id}: file list does not match the manifest sha256")
    return entries
