"""The layered state tree with fake states and elements (Issue #44, criterion 2)."""

from collections.abc import Mapping, Sequence

import pytest

from agl_agent.state import Element, Layer, Measurement, State, StateTree
from agl_contracts import ElementResult, FrameRef

type Seen = Mapping[str, float]
"""A fake picture: each element's name maps to its confidence; 0.5 or more passes."""

FRAME = FrameRef(frame_id=12)


def element(name: str, *, required: bool = True, uses_frame: bool = True) -> Element[Seen]:
    def measure(seen: Seen) -> Measurement:
        confidence = seen.get(name, 0.0)
        return Measurement(value=confidence, confidence=confidence, passed=confidence >= 0.5)

    return Element(
        name=name,
        detector="fake",
        version="1",
        measure=measure,
        uses_frame=uses_frame,
        required=required,
    )


IN_GAME = Layer[Seen](
    name="in_game",
    states=(
        State(name="free", elements=(element("hud"), element("no_bar"))),
        State(name="gathering", elements=(element("bar"),)),
    ),
)
CLIENT = Layer[Seen](
    name="client",
    states=(
        State(name="login", elements=(element("login_box"),)),
        State(
            name="game",
            elements=(element("minimap"), element("hint", required=False)),
            below=IN_GAME,
        ),
    ),
)
TREE = StateTree[Seen](version=3, root=CLIENT)


def test_a_decided_layer_leads_to_the_one_below() -> None:
    result = TREE.classify({"minimap": 0.9, "hud": 0.8, "no_bar": 0.7}, FRAME)
    assert result.states == ("game", "free")
    assert [layer.layer for layer in result.path] == ["client", "in_game"]


def test_a_layer_where_nothing_holds_is_unknown_and_the_tree_stops() -> None:
    result = TREE.classify({"minimap": 0.9}, FRAME)
    assert result.states == ("game",)
    last = result.path[-1]
    assert (last.layer, last.unknown, last.matched) == ("in_game", True, ())


def test_a_layer_where_several_hold_is_unknown_and_says_which() -> None:
    result = TREE.classify({"login_box": 0.9, "minimap": 0.9, "hud": 1.0}, FRAME)
    (only,) = result.path
    assert (only.unknown, only.matched) == (True, ("login", "game"))
    assert not any(r.name == "hud" for r in result.elements), "nothing below an unknown layer"


def test_confidence_is_the_smallest_required_element_by_default() -> None:
    result = TREE.classify({"minimap": 0.9, "hint": 0.1, "hud": 0.8, "no_bar": 0.6}, FRAME)
    assert [layer.confidence for layer in result.path] == [0.9, 0.6]


def test_an_optional_element_is_reported_but_decides_nothing() -> None:
    result = TREE.classify({"minimap": 0.9, "hint": 0.1}, FRAME)
    (hint,) = [r for r in result.elements if r.name == "hint"]
    assert (hint.required, hint.passed, hint.state) == (False, False, "game")
    assert result.states == ("game",)


def test_a_state_may_set_its_own_confidence_rule() -> None:
    def mean(results: Sequence[ElementResult]) -> float:
        return sum(r.confidence for r in results) / len(results)

    layer = Layer[Seen](
        name="l", states=(State(name="s", elements=(element("a"), element("b")), confidence=mean),)
    )
    result = StateTree[Seen](version=1, root=layer).classify({"a": 1.0, "b": 0.5}, FRAME)
    assert result.path[0].confidence == 0.75


def test_every_measurement_names_its_source() -> None:
    probe = element("probe", uses_frame=False)
    layer = Layer[Seen](name="l", states=(State(name="s", elements=(element("pic"), probe)),))
    result = StateTree[Seen](version=1, root=layer).classify({"pic": 1.0, "probe": 1.0}, FRAME)
    sources = {r.name: r.source for r in result.elements}
    assert sources["pic"].frame == FRAME
    assert sources["probe"].frame is None
    assert (sources["pic"].detector, sources["pic"].version) == ("fake", "1")


def test_the_tree_carries_its_version() -> None:
    assert TREE.version == 3
    with pytest.raises(ValueError, match="start at 1"):
        StateTree[Seen](version=0, root=CLIENT)


@pytest.mark.parametrize(
    "build",
    [
        lambda: State[Seen](name="s", elements=()),
        lambda: State[Seen](name="s", elements=(element("a", required=False),)),
        lambda: State[Seen](name="s", elements=(element("a"), element("a"))),
        lambda: Layer[Seen](name="l", states=()),
        lambda: Layer[Seen](name="l", states=(State(name="s", elements=(element("a"),)),) * 2),
        lambda: StateTree[Seen](
            version=1,
            root=Layer(
                name="l",
                states=(
                    State(
                        name="s",
                        elements=(element("a"),),
                        below=Layer(name="l", states=(State(name="t", elements=(element("b"),)),)),
                    ),
                ),
            ),
        ),
    ],
    ids=["no-elements", "no-required", "same-element", "no-states", "same-state", "same-layer"],
)
def test_a_malformed_definition_is_refused(build: object) -> None:
    assert callable(build)
    with pytest.raises(ValueError, match=r"needs|same|no states"):
        build()
