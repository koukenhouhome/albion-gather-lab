import importlib


def test_package_is_importable() -> None:
    module = importlib.import_module("agl_workbench")
    assert module.__doc__
