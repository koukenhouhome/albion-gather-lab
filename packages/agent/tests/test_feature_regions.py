"""Every feature says where it looks, and looks nowhere else (Issue #80, criterion 2)."""

import numpy as np
import pytest

from agl_agent.state import CALIBRATED_SIZE, GAME_TREE, Element, Feature, Layer, Scene
from agl_agent.state.screen import COMBAT_GLOW, NAME_PLATE, REGION_MAP, TARGET_PLATE
from agl_io.capture import Pixels
from agl_io.testing import GEOMETRY, make_frame


def elements() -> list[tuple[str, Element[Scene]]]:
    found: list[tuple[str, Element[Scene]]] = []
    stack: list[Layer[Scene]] = [GAME_TREE.root]
    while stack:
        for state in stack.pop().states:
            found.extend((state.name, element) for element in state.elements)
            if state.below is not None:
                stack.append(state.below)
    return found


FEATURES = {f.name: f for _, element in elements() for f in element.features}


def noise(seed: int) -> Pixels:
    shape = (GEOMETRY.height, GEOMETRY.width, 4)
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_every_element_that_looks_at_the_picture_names_its_features() -> None:
    assert len(FEATURES) == 13
    for state, element in elements():
        assert bool(element.features) == element.uses_frame, (state, element.name)


@pytest.mark.parametrize("feature", FEATURES.values(), ids=FEATURES.keys())
def test_the_regions_lie_in_the_client_area(feature: Feature) -> None:
    width, height = CALIBRATED_SIZE
    assert feature.rects
    for rect in feature.regions:
        assert rect.width > 0
        assert rect.height > 0
        assert 0 <= rect.x <= width - rect.width
        assert 0 <= rect.y <= height - rect.height


@pytest.mark.parametrize("plate", [False, True], ids=["plate_down", "plate_up"])
@pytest.mark.parametrize("feature", FEATURES.values(), ids=FEATURES.keys())
def test_only_the_regions_are_read(feature: Feature, plate: bool) -> None:
    """Everything outside the regions replaced: the value stays. The name plate is painted both
    ways, so that a gated feature is really read in one of them."""
    inside = noise(1)
    (rect,) = NAME_PLATE.rects
    colour = (170, 205, 230) if plate else (0, 0, 0)
    inside[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3] = colour
    other = noise(2)
    for r in feature.regions:
        part = np.s_[r.y : r.y + r.height, r.x : r.x + r.width]
        other[part] = inside[part]
    value = feature.measure(make_frame(1, 1, GEOMETRY, inside))
    assert feature.measure(make_frame(2, 2, GEOMETRY, other)) == value


def test_a_gated_feature_lists_the_gate_region_too() -> None:
    for feature in (REGION_MAP, TARGET_PLATE, COMBAT_GLOW):
        assert feature.regions == (*feature.rects, *NAME_PLATE.regions)
