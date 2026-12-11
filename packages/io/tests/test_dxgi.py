"""Choosing the DXGI output that shows the game window."""

from dataclasses import dataclass

from agl_io.capture.dxgi import find_output


@dataclass
class Output:
    devicename: str


def test_finds_the_output_by_gdi_device_name() -> None:
    outputs = [[Output("\\\\.\\DISPLAY1"), Output("\\\\.\\DISPLAY2")], [Output("\\\\.\\DISPLAY3")]]

    assert find_output(outputs, "\\\\.\\DISPLAY2") == (0, 1)
    assert find_output(outputs, "\\\\.\\display3") == (1, 0)
    assert find_output(outputs, "\\\\.\\DISPLAY9") is None
