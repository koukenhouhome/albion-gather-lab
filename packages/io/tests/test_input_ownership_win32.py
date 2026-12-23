"""The real machine-wide input ownership: a named mutex across processes (Issue #29, ADR 0013).

A child Python process takes ownership under a test-only mutex name; this process is refused and
told the child's pid, then takes over once the child is killed and learns that it died. Nothing
here sends input or installs a hook.
"""

import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

if sys.platform != "win32":  # pragma: no cover
    pytest.skip("Windows only", allow_module_level=True)

from agl_io.input import InputOwnedError, InputOwner, RawButton, RawKey
from agl_io.input.win32 import Win32InputOwnership, Win32InputSystem, read_owner

CHILD = """
import os
import sys
from pathlib import Path
from agl_io.input.win32 import Win32InputOwnership
ownership = Win32InputOwnership(Path(sys.argv[1]), "child", name=sys.argv[2])
print(os.getpid(), ownership.acquire(), flush=True)
sys.stdin.readline()
ownership.release()
"""


def mutex_name() -> str:
    return f"Global\\agl-test-{uuid.uuid4().hex}"


def child(marker: Path, name: str) -> tuple[subprocess.Popen[str], int]:
    """The child and the pid of its interpreter (a venv's python.exe is a launcher that starts
    the real interpreter as a process of its own)."""
    process = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(marker), name],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    pid, crashed = process.stdout.readline().split()
    assert crashed == "None"  # it took ownership; nobody had crashed before
    return process, int(pid)


def test_a_second_owner_in_the_same_process_is_refused(tmp_path: Path) -> None:
    name = mutex_name()
    first = Win32InputOwnership(tmp_path / "owner.json", "first", name=name)
    second = Win32InputOwnership(tmp_path / "owner.json", "second", name=name)
    assert first.acquire() is None
    try:
        with pytest.raises(InputOwnedError, match="first"):
            second.acquire()
    finally:
        first.release()
    assert second.acquire() is None  # free again after a clean release
    second.release()
    assert not (tmp_path / "owner.json").exists()


def test_another_process_owns_input_until_it_releases(tmp_path: Path) -> None:
    marker, name = tmp_path / "owner.json", mutex_name()
    process, pid = child(marker, name)
    mine = Win32InputOwnership(marker, "test", name=name)
    try:
        with pytest.raises(InputOwnedError) as raised:
            mine.acquire()
        assert raised.value.owner == InputOwner(pid, "child")
    finally:
        process.communicate("\n", timeout=10)

    assert mine.acquire() is None  # the child released cleanly: nothing to clean up
    mine.release()


def test_a_killed_owner_frees_input_and_is_reported_as_crashed(tmp_path: Path) -> None:
    marker, name = tmp_path / "owner.json", mutex_name()
    process, pid = child(marker, name)
    os.kill(pid, signal.SIGTERM)  # TerminateProcess on the interpreter: no atexit, no release
    process.wait(timeout=10)

    mine = Win32InputOwnership(marker, "test", name=name)
    crashed = mine.acquire()

    assert crashed == InputOwner(pid, "child")
    mine.release()


def test_an_unreadable_marker_names_an_unknown_owner(tmp_path: Path) -> None:
    marker = tmp_path / "owner.json"
    marker.write_text("{not json", encoding="utf-8")

    assert read_owner(marker) == InputOwner(0, "unknown: unreadable marker")
    assert read_owner(tmp_path / "missing.json") is None


def test_pressed_reads_key_state_as_down_events() -> None:
    """Only reads `GetAsyncKeyState`; what is down depends on the machine, so only the shape."""
    pressed = Win32InputSystem().pressed()

    assert all(isinstance(event, RawKey | RawButton) and event.down for event in pressed)
    keys = [(e.scan_code, e.extended) for e in pressed if isinstance(e, RawKey)]
    assert len(keys) == len(set(keys))
