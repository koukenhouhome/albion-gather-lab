"""The way round obstacles that really stopped the character (Issue #166, criteria 7 and 8).

The frames up to each picture are replayed, then a route is planned to where the character wanted
to go. In the first four it was stuck and got round on the right (the first two and `s19-03` are
one boulder; test_ground_real.py and test_policy_real.py have their story). In the last the goal
was put on a big boulder on purpose: the trial script walked straight through it. Skipped where
the pictures are not in `AGL_DATA_ROOT` (CI). The scores on labelled frames take minutes to read:
`uv run python -m agl_agent.terrain`.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from agl_agent.terrain import Blocked, Ground, NoRoute, Route, Source, plan_route
from agl_agent.terrain.camera import CHARACTER
from agl_agent.terrain.evaluate import frames_for, replay
from agl_agent.terrain.relief import GROUND

RUN = "frames/20261224-082518-9ad6"
STUCK = (
    (f"{RUN}/f31016.png", (1147, 341), 12),
    (f"{RUN}/f31270.png", (1222, 411), 14),
    ("recordings/i88/s19-03/s19-03-00061.png", (1152, 335), 60),
    ("recordings/i46/s4-02/20261220-000500-171-s4-02-0066.png", (652, 648), 45),
)
"""(picture, the target's client position, frames to replay before it)."""
BOULDER = "recordings/i60/s14-04/20261221-232938-876-s14-04-0170.png"

RIM = "recordings/i183/s32-01/s32-01-00207.png"
"""The character stands to the right of a boulder, before the ore it hides (Issue #184)."""
RAMP = "recordings/i188/s37-01/s37-01-00094.png"
CLIFF = "recordings/i188/s37-01/s37-01-00120.png"
"""Up a ramp between rocks to a plateau, then on to the edge of a cliff (Issue #188)."""
FOOT_OF_THE_RAMP = "recordings/i188/s38-01/s38-01-00136.png"
"""Down the same ramp (Issue #190)."""
PIT = "recordings/i172/s29-03/s29-03-00090.png"


def _picture(path: str) -> Path:
    root = os.environ.get("AGL_DATA_ROOT")
    if not root or not (Path(root) / path).is_file():
        pytest.skip(f"{path} is not in AGL_DATA_ROOT")
    return Path(root) / path


@pytest.mark.parametrize(("path", "goal", "history"), STUCK)
def test_the_route_takes_the_side_that_really_led_round(
    path: str, goal: tuple[int, int], history: int
) -> None:
    """As the agent plans it: the ore it wants is marked, and so is what stopped it on the way."""
    mapper = replay(frames_for(_picture(path), history=history))
    x, y = goal
    mapper.things([(x - 23, y - 27, x + 23, y + 27)])  # about the size of the detector's boxes
    mapper.stopped(mapper.chart().to_world(goal))
    chart = mapper.outlined()
    route = plan_route(chart, chart.to_world(goal))
    assert isinstance(route, Route)
    assert 2 <= len(route.clicks) <= 7
    ahead = goal[0] - CHARACTER[0], goal[1] - CHARACTER[1]
    offs = [
        ahead[0] * (y - CHARACTER[1]) - ahead[1] * (x - CHARACTER[0])
        for x, y in map(chart.to_client, route.clicks)
    ]
    assert max(offs, key=abs) > 0, "the widest point of the way is on its right"


def test_a_shallow_pit_neither_clears_the_map_nor_is_an_obstacle() -> None:
    """Issue #178: walking into the pit and out of it, the ground cannot be measured twice each.
    Issue #183: the part nobody walked on is ground too."""
    mapper = replay(frames_for(_picture(PIT), history=50))
    assert mapper.cleared is None
    chart = mapper.chart()
    # From the frame's own picture: the way through the pit, and the pit beside it.
    walked, beside = chart.to_world((1590, 810)), chart.to_world((1560, 690))
    assert chart.at(walked) == (Ground.GROUND, Source.WALKED)
    assert chart.at(beside)[0] is Ground.GROUND


def test_a_boulder_is_filled_up_to_its_foot() -> None:
    mapper = replay(frames_for(_picture(RIM)))
    before, after = mapper.chart(), mapper.outlined()
    foot, below = before.to_world((837, 530)), before.to_world((837, 640))
    assert before.at(foot)[0] is Ground.GROUND
    assert after.at(foot) == (Ground.OBSTACLE, Source.OUTLINE)
    assert after.at(below)[0] is Ground.GROUND
    assert after.at(after.character) == (Ground.GROUND, Source.WALKED)


def test_a_ramp_walked_up_is_free_and_the_rocks_beside_it_are_not() -> None:
    """On the way up the ground could not be measured four times in a row; the way walked stays."""
    mapper = replay(frames_for(_picture(RAMP), history=93))
    before, after = mapper.chart(), mapper.outlined()
    walked, beside = before.to_world((1658, 759)), before.to_world((1600, 700))
    assert before.at(walked) == (Ground.GROUND, Source.WALKED)
    assert before.at(beside)[0] is Ground.OBSTACLE
    assert after.at(beside)[0] is Ground.GROUND
    for rock in ((1212, 801), (1200, 650), (1880, 760)):
        assert after.at(after.to_world(rock))[0] is Ground.OBSTACLE, rock


def test_down_a_ramp_the_rocks_and_the_ground_ahead_are_measured() -> None:
    """Issue #190: the picture had almost nothing measured here, as the camera sank all the way."""
    mapper = replay(frames_for(_picture(FOOT_OF_THE_RAMP), history=90))
    chart, outlined = mapper.chart(), mapper.outlined()
    at = np.array([chart.character.x, chart.character.y])
    seen = chart.index(GROUND.astype(np.float64) + at)
    assert (chart.cells[seen[0], seen[1]] != Ground.UNKNOWN).mean() > 0.5
    for ground in ((1140, 600), (1500, 500), (1200, 750)):
        assert outlined.at(outlined.to_world(ground))[0] is Ground.GROUND, ground
    for rock in ((300, 390), (450, 200), (1130, 120)):
        assert outlined.at(outlined.to_world(rock))[0] is Ground.OBSTACLE, rock


def test_a_cliff_stays_an_obstacle_beside_the_way_along_its_edge() -> None:
    chart = replay(frames_for(_picture(CLIFF), history=119)).outlined()
    for cliff in ((725, 672), (300, 700)):
        assert chart.at(chart.to_world(cliff))[0] is Ground.OBSTACLE, cliff
    assert chart.at(chart.to_world((1300, 320)))[0] is Ground.OBSTACLE  # the boulder


def test_no_way_leads_onto_the_boulder() -> None:
    chart = replay(frames_for(_picture(BOULDER))).outlined()
    assert plan_route(chart, chart.to_world((960, 860))) == NoRoute(Blocked.GOAL_BLOCKED)
