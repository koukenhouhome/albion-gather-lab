"""DXGI Desktop Duplication backend through `dxcam` (MIT, Issue #5).

Duplicates the whole monitor the game window is on, as composed on screen, and crops the client
area out of it, so whatever covers the game window is captured too. The mouse pointer is never
drawn: Desktop Duplication reports it separately and dxcam does not composite it.
"""

import importlib
import threading
import time
from collections.abc import Sequence
from types import ModuleType
from typing import Final, Protocol, cast

from agl_contracts import SessionClock
from agl_io.capture._base import FrameSourceBase, client_rect
from agl_io.capture.frame import CaptureError, Pixels
from agl_io.window import Monitor, WindowSystem, client_geometry

_NS_PER_S: Final = 1_000_000_000


class _Duplicator(Protocol):
    latest_frame_ticks: int
    performance_frequency: int


class _Camera(Protocol):
    _duplicator: _Duplicator

    def grab(
        self,
        region: tuple[int, int, int, int] | None = None,
        copy: bool = True,
        new_frame_only: bool = True,
    ) -> Pixels | None: ...

    def release(self) -> None: ...


class _Output(Protocol):
    @property
    def devicename(self) -> str: ...


class _Factory(Protocol):
    outputs: list[list[_Output]]


class _DxcamModule(Protocol):
    def create(
        self, *, device_idx: int, output_idx: int, output_color: str, processor_backend: str
    ) -> _Camera: ...


def find_output(outputs: Sequence[Sequence[_Output]], device_name: str) -> tuple[int, int] | None:
    """(adapter index, output index) of the DXGI output named `device_name`, if any."""
    for device_idx, adapter_outputs in enumerate(outputs):
        for output_idx, output in enumerate(adapter_outputs):
            if output.devicename.casefold() == device_name.casefold():
                return device_idx, output_idx
    return None


def _dxgi_outputs(module: ModuleType) -> list[list[_Output]]:
    # dxcam has no public API that names its outputs; its factory keeps them in enumeration
    # order. Pinned by uv.lock; if a dxcam upgrade moves it, this fails loudly here.
    factory = cast(_Factory | None, getattr(module, "__factory", None))
    if factory is None:
        raise CaptureError("this dxcam version does not expose its outputs (dxcam.__factory)")
    return factory.outputs


class DxcamFrameSource(FrameSourceBase):
    """Capture the game's client area with DXGI Desktop Duplication.

    The monitor is chosen at start: the one the window is on. While the window is on another
    monitor or straddles two, frames are rejected. dxcam polls (`AcquireNextFrame` with a zero
    timeout), so a thread asks for a new frame every `poll_interval` seconds and the crop region
    follows the window on every grab.
    """

    source = "dxcam"

    def __init__(
        self,
        hwnd: int,
        system: WindowSystem,
        clock: SessionClock,
        *,
        poll_interval: float = 0.001,
    ) -> None:
        super().__init__(hwnd, system, clock)
        self._poll_interval = poll_interval
        self._camera: _Camera | None = None
        self._monitor: Monitor | None = None
        self._thread: threading.Thread | None = None

    def _start(self) -> None:
        monitor = self._system.monitor(self._hwnd)
        if monitor is None:
            raise CaptureError(f"window {self._hwnd:#x} is on no monitor")
        module = importlib.import_module("dxcam")
        output = find_output(_dxgi_outputs(module), monitor.device_name)
        if output is None:
            raise CaptureError(f"no DXGI output is named {monitor.device_name!r}")
        device_idx, output_idx = output
        try:
            self._camera = cast(_DxcamModule, module).create(
                device_idx=device_idx,
                output_idx=output_idx,
                output_color="BGRA",
                processor_backend="numpy",
            )
        except Exception as error:
            raise CaptureError(f"dxcam could not start: {error}") from error
        self._monitor = monitor
        self._thread = threading.Thread(target=self._run, name="agl-dxcam", daemon=True)
        self._thread.start()

    def _stop(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                # Releasing now would free buffers the stuck grab still uses; leak instead.
                raise CaptureError("dxcam capture thread did not stop within 5 s")
        if self._camera is not None:
            self._camera.release()

    def _run(self) -> None:
        camera, monitor = self._camera, self._monitor
        assert camera is not None
        assert monitor is not None
        while not self.stopping:
            try:
                if not self._grab_once(camera, monitor):
                    time.sleep(self._poll_interval)
            except Exception as error:  # keep capturing; the stats show the last error
                self._record_error(error)
                time.sleep(self._poll_interval)

    def _grab_once(self, camera: _Camera, monitor: Monitor) -> bool:
        """Grab one new frame if there is one; return whether a frame arrived."""
        geometry = client_geometry(self._system, self._hwnd)
        if geometry is None:
            return False
        client, screen = client_rect(geometry), monitor.rect
        if not screen.contains(client):
            # Grab one pixel only to learn whether a frame arrived, so that `rejected` counts
            # frames, not polls.
            if camera.grab(region=(0, 0, 1, 1), copy=False, new_frame_only=True) is None:
                return False
            self._reject()
            return True
        region = (
            client.left - screen.left,
            client.top - screen.top,
            client.right - screen.left,
            client.bottom - screen.top,
        )
        # copy=False: a view of dxcam's reusable buffer; _publish copies it once.
        pixels = camera.grab(region=region, copy=False, new_frame_only=True)
        if pixels is None:
            return False
        duplicator = camera._duplicator  # pyright: ignore[reportPrivateUsage]
        ticks, frequency = duplicator.latest_frame_ticks, duplicator.performance_frequency
        present_ns = ticks * _NS_PER_S // frequency if ticks > 0 and frequency > 0 else None
        self._publish(pixels, geometry, present_ns=present_ns)
        return True
