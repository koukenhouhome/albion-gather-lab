"""Tell that the node being gathered is used up, across frames (Issue #88).

    uv run --group detect python -m agl_agent.node_done [--dataset ID]   # evaluate (criterion 3)

`tracker` is the live part: plain Python on the state snapshot and node observations of each
frame. `labels`, `observe` and `score` evaluate it on the per-node datasets
(docs/datasets/node_done.md); only the evaluation command needs the `detect` group.
"""

from agl_agent.node_done.tracker import (
    LIVE_LABELS,
    NodeDone,
    NodeDoneParams,
    NodeDoneTracker,
    Phase,
    RoundEnded,
    TrackerEvent,
)

__all__ = [
    "LIVE_LABELS",
    "NodeDone",
    "NodeDoneParams",
    "NodeDoneTracker",
    "Phase",
    "RoundEnded",
    "TrackerEvent",
]
