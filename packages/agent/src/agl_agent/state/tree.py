"""The layered screen-state tree (ADR 0012, decision 1).

Each layer answers one question. Starting at the root layer, the tree measures the detection
elements of every state in the layer; a state holds when all its required elements pass. When
exactly one state holds, the tree goes into it and on to the layer below it; when none or several
hold, the layer is "unknown" and the tree stops there. Unknown is a regular result: it is where
Claude looks at the picture and adds detection elements.

The tree is generic over what it looks at (`I`), so it is tested with plain fakes; the game's tree
looks at a `Scene` (`agl_agent.state.window`).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import JsonValue

from agl_agent.state.feature import Feature
from agl_contracts import ElementResult, FrameRef, LayerResult, Source


@dataclass(frozen=True, slots=True)
class Measurement:
    """What one detection element measured in one look."""

    value: JsonValue
    confidence: float
    passed: bool
    """Whether `value` met the element's threshold."""


@dataclass(frozen=True, slots=True)
class Element[I]:
    """One detection element: a named measurement with a threshold built into `measure`.

    The region, method and threshold live in `measure` and its constants; `detector` and
    `version` say which code measured it, and `uses_frame` whether it looked at the picture.
    """

    name: str
    detector: str
    version: str
    measure: Callable[[I], Measurement]
    uses_frame: bool = True
    required: bool = True
    threshold: str | None = None
    """When the value passes, for people watching the tree (the workbench's live page, Issue
    #67), e.g. ">= 0.5". Display only: `measure` decides, and records do not carry it."""
    features: tuple[Feature, ...] = ()
    """What `measure` reads off the picture, for people watching the tree (Issue #80): where each
    feature looks and how far its value is from its threshold. The element's value holds one
    number per feature: the number itself for a single one, else a mapping by feature name.
    Empty for elements that do not look at the picture."""


type ConfidenceRule = Callable[[Sequence[ElementResult]], float]
"""How a state's confidence follows from its elements' results, when the minimum is not right."""


@dataclass(frozen=True, slots=True)
class State[I]:
    """One answer to its layer's question, with the layer below it, if any."""

    name: str
    elements: tuple[Element[I], ...]
    below: Layer[I] | None = None
    confidence: ConfidenceRule | None = None
    """Default: the smallest confidence among the required elements (ADR 0012, decision 1)."""

    def __post_init__(self) -> None:
        if not any(element.required for element in self.elements):
            raise ValueError(f"state {self.name!r} needs at least one required element")
        names = [element.name for element in self.elements]
        if len(set(names)) != len(names):
            raise ValueError(f"state {self.name!r} has two elements with the same name")


@dataclass(frozen=True, slots=True)
class Layer[I]:
    """One question and its mutually exclusive answers."""

    name: str
    states: tuple[State[I], ...]

    def __post_init__(self) -> None:
        if not self.states:
            raise ValueError(f"layer {self.name!r} has no states")
        names = [state.name for state in self.states]
        if len(set(names)) != len(names):
            raise ValueError(f"layer {self.name!r} has two states with the same name")


@dataclass(frozen=True, slots=True)
class Classification:
    """What the tree concluded about one input."""

    path: tuple[LayerResult, ...]
    elements: tuple[ElementResult, ...]

    @property
    def states(self) -> tuple[str, ...]:
        return tuple(layer.state for layer in self.path if layer.state is not None)


@dataclass(frozen=True, slots=True)
class StateTree[I]:
    """The whole tree. Raise `version` whenever a state, element or threshold changes."""

    version: int
    root: Layer[I]

    def __post_init__(self) -> None:
        if self.version < 1:
            raise ValueError("tree versions start at 1")
        layers: list[str] = []
        stack = [self.root]
        while stack:
            layer = stack.pop()
            layers.append(layer.name)
            stack.extend(state.below for state in layer.states if state.below is not None)
        if len(set(layers)) != len(layers):
            raise ValueError("two layers of the tree have the same name")

    def classify(self, seen: I, frame: FrameRef | None) -> Classification:
        """Walk the tree for `seen`; `frame` is what elements that use the picture looked at."""
        path: list[LayerResult] = []
        results: list[ElementResult] = []
        layer: Layer[I] | None = self.root
        while layer is not None:
            matched: list[tuple[State[I], list[ElementResult]]] = []
            for state in layer.states:
                measured = [
                    _measure(element, state.name, seen, frame) for element in state.elements
                ]
                results.extend(measured)
                if all(result.passed for result in measured if result.required):
                    matched.append((state, measured))
            names = tuple(state.name for state, _ in matched)
            if len(matched) != 1:
                path.append(
                    LayerResult(layer=layer.name, matched=names, state=None, confidence=None)
                )
                break
            state, measured = matched[0]
            path.append(
                LayerResult(
                    layer=layer.name,
                    matched=names,
                    state=state.name,
                    confidence=_confidence(state, measured),
                )
            )
            layer = state.below
        return Classification(path=tuple(path), elements=tuple(results))


def _measure[I](element: Element[I], state: str, seen: I, frame: FrameRef | None) -> ElementResult:
    measured = element.measure(seen)
    return ElementResult(
        state=state,
        name=element.name,
        value=measured.value,
        confidence=measured.confidence,
        passed=measured.passed,
        required=element.required,
        source=Source(
            detector=element.detector,
            version=element.version,
            frame=frame if element.uses_frame else None,
        ),
    )


def _confidence[I](state: State[I], measured: Sequence[ElementResult]) -> float:
    if state.confidence is not None:
        return state.confidence(measured)
    return min(result.confidence for result in measured if result.required)
