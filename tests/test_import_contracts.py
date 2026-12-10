"""The import-linter contract really rejects imports against ADR 0002's dependency direction.

`lint-imports` passing on the real packages only shows that nothing violates the rule today. These
tests copy the packages into a temporary directory, add one import, and check that the contract
from pyproject.toml rejects every forbidden direction and accepts the allowed ones, so a contract
that is loosened by mistake fails here.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "agl_contracts": "contracts",
    "agl_io": "io",
    "agl_agent": "agent",
    "agl_workbench": "workbench",
}


def lint_imports_with(
    tmp_path: Path, importer: str, imported: str
) -> subprocess.CompletedProcess[str]:
    src = tmp_path / "src"
    for module, directory in PACKAGES.items():
        shutil.copytree(ROOT / "packages" / directory / "src" / module, src / module)
    (src / importer / "_probe.py").write_text(f"import {imported}\n", encoding="utf-8")
    lint_imports = shutil.which("lint-imports", path=str(Path(sys.executable).parent))
    assert lint_imports, "lint-imports is not installed in this environment"
    # PYTHONPATH comes before the editable installs, so the copies shadow the real packages.
    env = {**os.environ, "PYTHONPATH": str(src)}
    return subprocess.run(
        [lint_imports, "--config", str(ROOT / "pyproject.toml"), "--no-cache"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("importer", "imported"),
    [
        ("agl_contracts", "agl_io"),
        ("agl_contracts", "agl_agent"),
        ("agl_io", "agl_agent"),
        ("agl_io", "agl_workbench"),
        ("agl_agent", "agl_workbench"),
        ("agl_workbench", "agl_agent"),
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
    ],
)
def test_allowed_import_is_accepted(tmp_path: Path, importer: str, imported: str) -> None:
    result = lint_imports_with(tmp_path, importer, imported)
    assert result.returncode == 0, result.stdout
