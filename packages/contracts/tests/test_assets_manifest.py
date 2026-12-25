"""Contract tests for the asset manifest format (Issue #8, criterion 1)."""

import pytest

from agl_contracts.assets import (
    DatasetPurpose,
    ManifestError,
    ModelAsset,
    TreeEntry,
    format_listing,
    parse_listing,
    parse_manifest,
    tree_hash,
)

SHA = "0" * 64
COMMIT = "a" * 40


def model_toml(path: str = "models/m/best.pt", extra: str = "") -> str:
    return f"""
[[assets]]
id = "m"
kind = "model"
description = "a model"
path = "{path}"
size = 1
sha256 = "{SHA}"
model_card = "docs/models/m.md"
{extra}
"""


def dataset_toml(dataset_id: str = "d", purpose: str = "training", path: str = "") -> str:
    return f"""
[[assets]]
id = "{dataset_id}"
kind = "dataset"
description = "a dataset"
purpose = "{purpose}"
path = "{path or "datasets/" + dataset_id}"
files = 0
size = 0
sha256 = "{SHA}"
file_list = "assets/datasets/{dataset_id}.files.tsv"
"""


def manifest(*entries: str) -> str:
    return "schema_version = 1\n" + "".join(entries)


def test_minimal_manifest_parses() -> None:
    parsed = parse_manifest(
        manifest(model_toml(extra='trained_on = ["d"]'), dataset_toml())
        + f"""
[assets.source]
repository = "old"
path = "datasets/derived/d"
commit = "{COMMIT}"
tracked = true
"""
    )
    model = parsed.get("m")
    assert isinstance(model, ModelAsset)
    assert model.trained_on == ("d",)
    dataset = parsed.get("d")
    assert dataset.source is not None
    assert dataset.source.tracked


def test_empty_manifest_is_valid() -> None:
    assert parse_manifest("schema_version = 1\nassets = []\n").assets == ()


@pytest.mark.parametrize(
    "path",
    [
        "C:/data/best.pt",
        "C:data/best.pt",
        "/data/best.pt",
        "//server/share/best.pt",
        "~/best.pt",
        "F:\\\\agl-data\\\\best.pt",
        "models\\\\best.pt",
        "../best.pt",
        "models/../best.pt",
        "./best.pt",
        "models//best.pt",
        "models/",
        "",
    ],
)
def test_absolute_or_unnormalized_paths_are_rejected(path: str) -> None:
    with pytest.raises(ManifestError):
        parse_manifest(manifest(model_toml(path=path)))


@pytest.mark.parametrize("field", ["model_card", "path"])
def test_absolute_repo_paths_are_rejected(field: str) -> None:
    text = manifest(model_toml()).replace(f'{field} = "', f'{field} = "D:/x/')
    with pytest.raises(ManifestError, match="absolute"):
        parse_manifest(text)


def test_absolute_source_path_is_rejected() -> None:
    text = manifest(model_toml()) + (
        f'[assets.source]\nrepository = "old"\npath = "D:/KOU/old/best.pt"\n'
        f'commit = "{COMMIT}"\ntracked = false\n'
    )
    with pytest.raises(ManifestError, match="absolute"):
        parse_manifest(text)


@pytest.mark.parametrize(
    "text",
    [
        "schema_version = 2\nassets = []\n",
        manifest(model_toml(extra="unknown = 1")),
        manifest(model_toml().replace("size = 1", 'size = "1"')),
        manifest(model_toml().replace("size = 1", "size = -1")),
        manifest(model_toml().replace(SHA, "ABC")),
        manifest(model_toml().replace('kind = "model"', 'kind = "weights"')),
        manifest(model_toml().replace('model_card = "docs/models/m.md"', "")),
        manifest(dataset_toml(purpose="validation")),
        manifest(model_toml(), model_toml(path="models/other.pt")),
        manifest(dataset_toml("a", path="datasets/x"), dataset_toml("b", path="datasets/x/y")),
        manifest(model_toml(extra='trained_on = ["nope"]')),
        "schema_version = 1\nassets = [\n",
        "schema_version = 1\nwhen = 2026-12-18\nassets = []\n",
    ],
    ids=[
        "schema-version",
        "unknown-key",
        "string-size",
        "negative-size",
        "bad-sha",
        "unknown-kind",
        "model-without-card",
        "unknown-purpose",
        "duplicate-id",
        "overlapping-paths",
        "trained-on-unknown",
        "bad-toml",
        "toml-datetime",
    ],
)
def test_invalid_manifests_are_rejected(text: str) -> None:
    with pytest.raises(ManifestError):
        parse_manifest(text)


def test_model_must_not_train_on_a_holdout_test_set() -> None:
    text = manifest(
        model_toml(extra='trained_on = ["test"]'),
        dataset_toml("test", purpose=DatasetPurpose.HOLDOUT_TEST.value),
    )
    with pytest.raises(ManifestError, match="holdout"):
        parse_manifest(text)


def companion_toml(path: str) -> str:
    return f'companions = [{{ path = "{path}", size = 1, sha256 = "{SHA}" }}]'


def test_a_model_can_name_the_files_it_needs() -> None:
    parsed = parse_manifest(manifest(model_toml(extra=companion_toml("models/m/table.yml"))))
    model = parsed.get("m")
    assert isinstance(model, ModelAsset)
    (companion,) = model.companions
    assert (companion.path, companion.size) == ("models/m/table.yml", 1)


@pytest.mark.parametrize("path", ["models/m/best.pt", "datasets/d/table.yml", "C:/table.yml"])
def test_companions_must_not_overlap_other_files_or_be_absolute(path: str) -> None:
    with pytest.raises(ManifestError):
        parse_manifest(manifest(model_toml(extra=companion_toml(path)), dataset_toml()))


def test_listing_is_canonical_and_hash_tracks_content() -> None:
    entries = [TreeEntry("b.txt", 2, "b" * 64), TreeEntry("a/x.png", 1, "a" * 64)]
    text = format_listing(entries)
    assert text == f"a/x.png\t1\t{'a' * 64}\nb.txt\t2\t{'b' * 64}\n"
    assert parse_listing(text) == sorted(entries)
    changed = [TreeEntry("b.txt", 2, "c" * 64), entries[1]]
    assert tree_hash(changed) != tree_hash(entries)
    assert tree_hash(reversed(entries)) == tree_hash(entries)


@pytest.mark.parametrize(
    "text",
    [
        f"b\t1\t{SHA}\na\t1\t{SHA}\n",  # unsorted
        f"a\t1\t{SHA}\r\n",  # CRLF
        f"a\t1\t{SHA}",  # no final newline
        f"a\t1\t{SHA}\na\t1\t{SHA}\n",  # duplicate
        f"C:/a\t1\t{SHA}\n",  # absolute
        f"a\tx\t{SHA}\n",  # bad size
        "a\t1\tabc\n",  # bad hash
        "a\t1\n",  # missing field
    ],
)
def test_non_canonical_listings_are_rejected(text: str) -> None:
    with pytest.raises(ManifestError):
        parse_listing(text)


def test_paths_differing_only_in_case_overlap() -> None:
    text = manifest(
        dataset_toml("a", path="datasets/Tin"), dataset_toml("b", path="datasets/tin/x")
    )
    with pytest.raises(ManifestError, match="overlap"):
        parse_manifest(text)


def test_non_ascii_digits_are_rejected_in_listings() -> None:
    with pytest.raises(ManifestError):
        parse_listing(f"a\t²\t{SHA}\n")


@pytest.mark.parametrize("value", ["true", "1.0"])
def test_schema_version_must_be_an_integer(value: str) -> None:
    with pytest.raises(ManifestError, match="integer"):
        parse_manifest(f"schema_version = {value}\nassets = []\n")


def test_huge_sizes_are_rejected_in_listings() -> None:
    with pytest.raises(ManifestError):
        parse_listing(f"a\t{'1' * 5000}\t{SHA}\n")
