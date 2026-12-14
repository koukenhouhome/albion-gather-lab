"""Screen capture and the single input execution layer (ADR 0004, 0005).

Shared by the agent and the workbench; depends only on agl_contracts.

- `agl_io.window`: find the game window and its client area (Issue #5).
- `agl_io.capture`: frame sources that keep only the newest frame (Issue #5).
- `agl_io.bench`: the capture benchmark behind `python -m agl_io` (Issue #5).
- `agl_io.input`: the one input layer, with every safety limit of ADR 0004 (Issue #6).
"""
