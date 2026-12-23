"""The evaluation's view of a verdict on a saved frame; loading and judging the frame live in
`agl_agent.state.saved` (Issue #78)."""

from agl_agent.state import VISIBLE, Classification
from agl_agent.state_eval.report import Prediction


def prediction(result: Classification) -> Prediction:
    """The part of the verdict below the window layer."""
    path = result.path
    if not path or path[0].state != VISIBLE:
        raise ValueError(f"the window layer did not judge the window visible: {path!r}")
    below = path[1:]
    states = tuple(layer.state for layer in below if layer.state is not None)
    last = below[-1] if below else None
    if last is None or last.state is not None:
        return Prediction(states=states)
    return Prediction(states=states, unknown_at=last.layer, matched=tuple(last.matched))
