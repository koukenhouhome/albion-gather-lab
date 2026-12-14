"""Shared fixtures. The input rig wires the controller to fakes only: no real input (ADR 0004)."""

from collections.abc import Iterator

import pytest

from agl_io.testing import InputRig


@pytest.fixture
def rig() -> Iterator[InputRig]:
    rig = InputRig()
    rig.controller.start(watchdog=False)
    yield rig
    rig.controller.close()
