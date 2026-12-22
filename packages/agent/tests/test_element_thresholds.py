"""Elements that judge the picture state their threshold for people to read (Issue #67)."""

from agl_agent.state import GAME_TREE, Layer, Scene
from agl_agent.state.screen import NAME_PLATE, TARGET_PLATE, any_present, none_present, present


def picture_layers() -> list[Layer[Scene]]:
    """The layers below the window layer: those that look at the picture."""
    layers: list[Layer[Scene]] = []
    stack = [state.below for state in GAME_TREE.root.states if state.below is not None]
    while stack:
        layer = stack.pop()
        layers.append(layer)
        stack.extend(state.below for state in layer.states if state.below is not None)
    return layers


def test_every_picture_element_states_its_threshold() -> None:
    elements = [e for layer in picture_layers() for s in layer.states for e in s.elements]
    assert elements
    assert all(element.threshold for element in elements)


def test_the_text_says_which_way_the_value_passes() -> None:
    assert present(NAME_PLATE).threshold == f">= {NAME_PLATE.threshold}"
    both = (NAME_PLATE, TARGET_PLATE)
    expected = f"hud_name_plate >= {NAME_PLATE.threshold}, target_name_plate >= 0.5"
    assert any_present("either", both).threshold == f"any of {expected}"
    assert none_present("neither", both).threshold == f"none of {expected}"
