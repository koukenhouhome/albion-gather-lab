"""The verify command reports missing and changed files (Issue #8, criterion 2).

Builds a small data directory and repository in a temporary directory, so it needs no real assets.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest

from agl_contracts.assets import (
    Problem,
    format_listing,
    hash_file,
    load_manifest,
    scan_tree,
    tree_hash,
    verify_manifest,
)
from agl_contracts.assets import verify as verify_module
from agl_contracts.assets.__main__ import EXIT_MISMATCH, EXIT_OK, EXIT_UNUSABLE, main


class Layout:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = tmp_path / "repo"
        self.data = tmp_path / "data"
        self.manifest = self.repo / "assets" / "manifest.toml"
        self.weights = self.data / "models" / "m" / "best.pt"
        self.dataset = self.data / "datasets" / "d"

        self.weights.parent.mkdir(parents=True)
        self.weights.write_bytes(b"weights")
        (self.dataset / "images").mkdir(parents=True)
        (self.dataset / "images" / "a.png").write_bytes(b"png-a")
        (self.dataset / "labels").mkdir()
        (self.dataset / "labels" / "a.txt").write_bytes(b"0 0.5 0.5 0.1 0.1\n")
        (self.dataset / "data.yaml").write_bytes(b"train: images\n")

        entries = scan_tree(self.dataset)
        listing = self.repo / "assets" / "datasets" / "d.files.tsv"
        listing.parent.mkdir(parents=True)
        listing.write_bytes(format_listing(entries).encode())
        weights = hash_file(self.weights)
        self.manifest.write_text(
            f"""schema_version = 1

[[assets]]
id = "m"
kind = "model"
description = "a model"
path = "models/m/best.pt"
size = {weights.size}
sha256 = "{weights.sha256}"
model_card = "docs/models/m.md"
trained_on = ["d"]

[[assets]]
id = "d"
kind = "dataset"
description = "a dataset"
purpose = "training"
path = "datasets/d"
files = {len(entries)}
size = {sum(e.size for e in entries)}
sha256 = "{tree_hash(entries)}"
file_list = "assets/datasets/d.files.tsv"
ignore = ["labels/*.cache"]
""",
            encoding="utf-8",
        )

    def verify(self) -> dict[str, list[tuple[Problem, str]]]:
        reports = verify_manifest(load_manifest(self.manifest), self.data, self.repo)
        return {r.asset_id: [(f.problem, f.path) for f in r.findings] for r in reports}

    def cli(self, *extra: str) -> int:
        return main(
            ["verify", "--manifest", str(self.manifest), "--data-root", str(self.data), *extra]
        )


@pytest.fixture
def layout(tmp_path: Path) -> Layout:
    return Layout(tmp_path)


def test_intact_assets_pass(layout: Layout, capsys: pytest.CaptureFixture[str]) -> None:
    assert layout.verify() == {"m": [], "d": []}
    assert layout.cli() == EXIT_OK
    assert "2 asset(s) checked, 0 failed" in capsys.readouterr().out


def test_missing_model_file_is_reported(layout: Layout, capsys: pytest.CaptureFixture[str]) -> None:
    layout.weights.unlink()
    assert layout.verify()["m"] == [(Problem.MISSING, "models/m/best.pt")]
    assert layout.cli() == EXIT_MISMATCH
    out = capsys.readouterr().out
    assert "FAIL  m" in out
    assert "MISSING" in out


def test_changed_byte_is_a_sha256_mismatch(
    layout: Layout, capsys: pytest.CaptureFixture[str]
) -> None:
    layout.weights.write_bytes(b"weighTs")  # same size, different content
    expected = load_manifest(layout.manifest).get("m").sha256
    assert layout.verify()["m"] == [(Problem.SHA256_MISMATCH, "models/m/best.pt")]
    assert layout.cli() == EXIT_MISMATCH
    out = capsys.readouterr().out
    assert "SHA256 MISMATCH" in out
    assert f"expected {expected}" in out


def test_truncated_file_is_a_size_mismatch(layout: Layout) -> None:
    layout.weights.write_bytes(b"w")
    assert layout.verify()["m"] == [(Problem.SIZE_MISMATCH, "models/m/best.pt")]


def test_a_models_companion_files_are_checked_too(layout: Layout) -> None:
    table = layout.weights.with_name("table.yml")
    table.write_bytes(b"characters")
    entry = hash_file(table)
    line = f'companions = [{{ path = "models/m/table.yml", size = {entry.size}, sha256 = "'
    text = layout.manifest.read_text(encoding="utf-8")
    text = text.replace('trained_on = ["d"]', f'trained_on = ["d"]\n{line}{entry.sha256}" }}]')
    layout.manifest.write_text(text, encoding="utf-8")
    assert layout.verify()["m"] == []

    table.write_bytes(b"characterZ")
    assert layout.verify()["m"] == [(Problem.SHA256_MISMATCH, "models/m/table.yml")]
    table.unlink()
    layout.weights.unlink()
    assert layout.verify()["m"] == [
        (Problem.MISSING, "models/m/best.pt"),
        (Problem.MISSING, "models/m/table.yml"),
    ]


def test_dataset_problems_name_the_file(layout: Layout) -> None:
    (layout.dataset / "images" / "a.png").unlink()
    (layout.dataset / "labels" / "a.txt").write_bytes(b"1 0.5 0.5 0.1 0.1\n")
    (layout.dataset / "images" / "new.png").write_bytes(b"new")
    assert layout.verify()["d"] == [
        (Problem.MISSING, "datasets/d/images/a.png"),
        (Problem.UNEXPECTED, "datasets/d/images/new.png"),
        (Problem.SHA256_MISMATCH, "datasets/d/labels/a.txt"),
    ]


def test_ignored_files_do_not_count(layout: Layout) -> None:
    (layout.dataset / "labels" / "train.cache").write_bytes(b"cache")
    assert layout.verify()["d"] == []


def test_missing_dataset_directory_is_one_finding(layout: Layout) -> None:
    for path in sorted(layout.dataset.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    layout.dataset.rmdir()
    assert layout.verify()["d"] == [(Problem.MISSING, "datasets/d")]


def test_only_named_assets_are_checked(layout: Layout) -> None:
    layout.weights.unlink()
    assert layout.cli("--id", "d") == EXIT_OK


def test_unusable_inputs_exit_with_2(
    layout: Layout, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGL_DATA_ROOT", raising=False)
    assert main(["verify", "--manifest", str(layout.manifest)]) == EXIT_UNUSABLE
    assert layout.cli("--id", "nope") == EXIT_UNUSABLE
    missing_root = ["--data-root", str(tmp_path / "nope")]
    assert main(["verify", "--manifest", str(layout.manifest), *missing_root]) == EXIT_UNUSABLE
    assert layout.cli("--manifest", str(tmp_path / "nope.toml")) == EXIT_UNUSABLE


def test_tampered_file_list_is_unusable(layout: Layout) -> None:
    listing = layout.repo / "assets" / "datasets" / "d.files.tsv"
    listing.write_bytes(listing.read_bytes().replace(b"data.yaml", b"data.yml"))
    assert layout.cli() == EXIT_UNUSABLE


def test_data_root_comes_from_the_environment(
    layout: Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGL_DATA_ROOT", str(layout.data))
    assert main(["verify", "--manifest", str(layout.manifest)]) == EXIT_OK


def test_describe_writes_the_file_list(
    layout: Layout, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "list.tsv"
    assert main(["describe", str(layout.dataset), "--list", str(out)]) == EXIT_OK
    listing = layout.repo / "assets" / "datasets" / "d.files.tsv"
    assert out.read_bytes() == listing.read_bytes()
    assert main(["describe", str(layout.weights)]) == EXIT_OK
    assert f'sha256 = "{hash_file(layout.weights).sha256}"' in capsys.readouterr().out


def test_file_list_that_is_not_utf8_is_unusable(layout: Layout) -> None:
    listing = layout.repo / "assets" / "datasets" / "d.files.tsv"
    listing.write_bytes(listing.read_text(encoding="utf-8").encode("utf-16"))
    assert layout.cli() == EXIT_UNUSABLE


def test_file_list_must_not_contain_ignored_files(layout: Layout) -> None:
    layout.manifest.write_text(
        layout.manifest.read_text(encoding="utf-8").replace("labels/*.cache", "labels/*.txt"),
        encoding="utf-8",
    )
    assert layout.cli() == EXIT_UNUSABLE


def test_unreadable_data_file_is_reported_as_such(
    layout: Layout, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def locked(path: Path) -> object:
        raise PermissionError(13, "locked", str(path))

    monkeypatch.setattr(verify_module, "hash_file", locked)
    assert layout.cli("--id", "m") == EXIT_UNUSABLE
    assert "cannot read a file in the data directory" in capsys.readouterr().err


def test_unreadable_directory_fails_the_scan(
    layout: Layout, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real_walk = Path.walk

    def walk(
        self: Path, top_down: bool = True, on_error: object = None, follow_symlinks: bool = False
    ) -> Iterator[tuple[Path, list[str], list[str]]]:
        assert callable(on_error)
        on_error(PermissionError(13, "Access is denied", str(self / "images")))
        return real_walk(self, top_down=top_down, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "walk", walk)
    assert layout.cli("--id", "d") == EXIT_UNUSABLE
    assert main(["describe", str(layout.dataset)]) == EXIT_UNUSABLE
    assert "Access is denied" in capsys.readouterr().err


def test_describe_refuses_names_the_listing_cannot_hold(
    layout: Layout, capsys: pytest.CaptureFixture[str]
) -> None:
    (layout.dataset / "~lock.txt").write_bytes(b"x")
    assert main(["describe", str(layout.dataset)]) == EXIT_UNUSABLE
    assert "cannot be registered" in capsys.readouterr().err
