"""Which zone the player is in, read off the line under the minimap (Issue #92).

    uv run --group ocr python -m agl_agent.zone   # check it on the labelled lines

`ZoneReader.look` takes one frame and says the zone's name or why it is unknown (`ZoneReading`).
Zones with a kept picture are told by comparing the line with it; the others are read by the text
recogniser (`agl_agent.ocr`, optional) and get a picture once the evidence is good enough. The
workbench runs it twice a second and keeps what it learns (`agl_workbench.zones`).

This is an input of the world model, not of the state tree: `agl_agent.state` never imports it.
"""

from agl_agent.zone.allowed import SELF_DEFENCE_ZONES, in_allowed_zone
from agl_agent.zone.known import KnownZone, KnownZones, ZoneMatch, built_in_zones
from agl_agent.zone.line import (
    ZONE_LINE_RECT,
    ZoneLine,
    find_line,
    load_line_picture,
    read_line,
)
from agl_agent.zone.names import misread_of
from agl_agent.zone.reader import CONFIRM_LOOKS, LEARN_SCENES, ZoneLook, ZoneReader

__all__ = [
    "CONFIRM_LOOKS",
    "LEARN_SCENES",
    "SELF_DEFENCE_ZONES",
    "ZONE_LINE_RECT",
    "KnownZone",
    "KnownZones",
    "ZoneLine",
    "ZoneLook",
    "ZoneMatch",
    "ZoneReader",
    "built_in_zones",
    "find_line",
    "in_allowed_zone",
    "load_line_picture",
    "misread_of",
    "read_line",
]
