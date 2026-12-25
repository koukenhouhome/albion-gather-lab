"""The import-linter contracts really reject imports that break ADR 0002 (and ADR 0012, decision 9).

`lint-imports` passing on the real packages only shows that nothing breaks the rules today. These
tests copy the packages into a temporary directory, add one import, and check that the contracts
from pyproject.toml reject every forbidden direction and accept the allowed ones, so a contract
that is loosened by mistake fails here.
"""

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "pyproject.toml"
ROOT_PACKAGES: list[str] = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["tool"][
    "importlinter"
]["root_packages"]


def lint_imports_with(
    tmp_path: Path, importer: str, imported: str
) -> subprocess.CompletedProcess[str]:
    src = tmp_path / "src"
    for module in ROOT_PACKAGES:
        (package,) = ROOT.glob(f"packages/*/src/{module}")
        shutil.copytree(package, src / module)
    (src / importer.replace(".", "/") / "_probe.py").write_text(
        f"import {imported}\n", encoding="utf-8"
    )
    lint_imports = shutil.which("lint-imports", path=str(Path(sys.executable).parent))
    assert lint_imports, "lint-imports is not installed in this environment"
    # PYTHONPATH comes before the editable installs, so the copies shadow the real packages.
    env = {**os.environ, "PYTHONPATH": str(src)}
    return subprocess.run(
        [lint_imports, "--config", str(CONFIG), "--no-cache"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_every_root_package_exists() -> None:
    for module in ROOT_PACKAGES:
        assert len(list(ROOT.glob(f"packages/*/src/{module}"))) == 1, module


@pytest.mark.parametrize(
    ("importer", "imported"),
    [
        ("agl_contracts", "agl_io"),
        ("agl_contracts", "agl_agent"),
        ("agl_contracts", "agl_workbench"),
        ("agl_io", "agl_agent"),
        ("agl_io", "agl_workbench"),
        ("agl_agent", "agl_workbench"),
        ("agl_workbench", "agl_agent.baseline_eval"),
        ("agl_workbench", "agl_agent.ocr.evaluate"),
        ("agl_agent.state", "agl_agent.ocr"),
        ("agl_contracts", "cv2"),
        ("agl_contracts", "torch"),
    ],
)
def test_forbidden_import_is_rejected(tmp_path: Path, importer: str, imported: str) -> None:
    result = lint_imports_with(tmp_path, importer, imported)
    assert result.returncode != 0, result.stdout
    assert f"{importer}._probe -> {imported}" in result.stdout


@pytest.mark.parametrize(
    ("importer", "imported"),
    [
        ("agl_io", "agl_contracts"),
        ("agl_agent", "agl_io"),
        ("agl_agent", "agl_contracts"),
        ("agl_workbench", "agl_io"),
        ("agl_workbench", "agl_contracts"),
        ("agl_workbench", "agl_agent.state"),
        ("agl_workbench", "agl_agent.ocr"),
        ("agl_io", "cv2"),
        ("agl_agent", "torch"),
    ],
)
def test_allowed_import_is_accepted(tmp_path: Path, importer: str, imported: str) -> None:
    result = lint_imports_with(tmp_path, importer, imported)
    assert result.returncode == 0, result.stdout
