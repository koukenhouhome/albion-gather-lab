"""Shared fixtures: the workbench on fakes, alone or as a running HTTP service."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agl_workbench.testing import BASE_URL, WorkbenchRig
from agl_workbench.web import create_app


@pytest.fixture
def rig(tmp_path: Path) -> WorkbenchRig:
    return WorkbenchRig(tmp_path)


@pytest.fixture
def client(rig: WorkbenchRig) -> Iterator[TestClient]:
    """The running service; entering the client runs the lifespan, as uvicorn does."""
    with TestClient(create_app(rig.workbench, rig.config), base_url=BASE_URL) as client:
        yield client
