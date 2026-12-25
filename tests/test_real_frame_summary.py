"""The root conftest.py makes skipped real-frame tests visible (Issue #148, criterion 7)."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
SKIPPING = "import pytest\n\n\ndef test_x():\n    pytest.skip(\"no 'recordings' here\")\n"
PASSING = "def test_y():\n    pass\n"


def _run(directory: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    shutil.copy(ROOT / "conftest.py", directory)
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *arguments, "."]
    return subprocess.run(command, cwd=directory, capture_output=True, text=True, check=False)


def test_a_skipped_real_frame_test_is_counted_with_its_reason(tmp_path: Path) -> None:
    (tmp_path / "test_a_real.py").write_text(SKIPPING, encoding="utf-8")
    module = f"{SKIPPING}\n\npytestmark = pytest.mark.skipif(True, reason='no data root')\n"
    (tmp_path / "test_b_real.py").write_text(module, encoding="utf-8")

    result = _run(tmp_path)

    assert result.returncode == 0
    assert "2 real-frame tests (*_real.py) were skipped" in result.stdout
    assert "1  no 'recordings' here\n" in result.stdout
    assert "1  no data root\n" in result.stdout


def test_require_real_fails_on_a_skip(tmp_path: Path) -> None:
    (tmp_path / "test_a_real.py").write_text(SKIPPING, encoding="utf-8")

    assert _run(tmp_path, "--require-real").returncode == 1


def test_other_skips_and_passing_tests_are_left_alone(tmp_path: Path) -> None:
    (tmp_path / "test_a.py").write_text(SKIPPING, encoding="utf-8")
    (tmp_path / "test_b_real.py").write_text(PASSING, encoding="utf-8")

    result = _run(tmp_path, "--require-real")

    assert result.returncode == 0
    assert "real-frame tests" not in result.stdout
