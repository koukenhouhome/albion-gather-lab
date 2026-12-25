"""Obstacles around the character, seen by motion parallax, and the way round them (Issue #166).

    pan = PanEstimator()
    mapper = TerrainMapper()
    for each frame:
        mapper.see(frame.pixels, pan.update(frame.pixels), seconds, zone)
    chart = mapper.chart()
    route = plan_route(chart, chart.to_world((x, y)))    # Route or NoRoute

`camera` turns client pixels into places on the ground, `relief` measures heights from two frames,
`chart` adds them up into a map, `route` plans on it, `evaluate` scores it on labelled frames. It
is perception and planning only: nothing here sends input, and the rule agent does not use it yet.
Results and limits: docs/trials/2026-12-25-obstacle-parallax.md.
"""

from agl_agent.terrain.chart import CELL_PX, Chart, Ground, Source, TerrainMapper
from agl_agent.terrain.relief import Reason, Relief, Unusable
from agl_agent.terrain.route import Blocked, NoRoute, Route, plan_route

__all__ = [
    "CELL_PX",
    "Blocked",
    "Chart",
    "Ground",
    "NoRoute",
    "Reason",
    "Relief",
    "Route",
    "Source",
    "TerrainMapper",
    "Unusable",
    "plan_route",
]
