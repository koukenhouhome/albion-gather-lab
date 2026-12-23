"""Live resource node detection (Issue #87): frame -> node observations.

    uv run --group detect python -m agl_agent.nodes   # consistency with baseline_eval, latency

`detector` (interface and `observe_frame`), `compare` and `testing` are plain Python and NumPy;
`ultralytics_detector` needs the optional `detect` dependency group. The workbench does not run
it yet: wiring it into the loop belongs to the rule agent (#89).
"""

from agl_agent.nodes.detector import (
    DEFAULT_MIN_CONFIDENCE,
    BgrImage,
    NodeDetector,
    RawDetection,
    bgra_to_bgr,
    model_version_from_sha256,
    observe_frame,
)

__all__ = [
    "DEFAULT_MIN_CONFIDENCE",
    "BgrImage",
    "NodeDetector",
    "RawDetection",
    "bgra_to_bgr",
    "model_version_from_sha256",
    "observe_frame",
]
