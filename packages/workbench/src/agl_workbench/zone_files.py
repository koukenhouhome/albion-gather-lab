"""Where the pictures of learned zones are kept (Issue #92).

Each is a pair in `AGL_DATA_ROOT/zones`: `<zone_id>.png`, the line under the minimap cut from a
frame without loss, and `<zone_id>.json`, what it shows and where it came from. Files, as the avatar
baselines are, because they are what the recogniser compares with, not facts to query; the zone
itself has its row in `maps`. Nothing is overwritten or deleted. To make the workbench forget a
zone it learned wrongly, delete its pair and restart.
"""

import hashlib
import re
import sys
from pathlib import Path
from typing import Annotated, Protocol

import cv2
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from agl_agent.zone import KnownZone, load_line_picture
from agl_workbench.evidence import write_whole


class ZoneRecord(BaseModel):
    """What a kept picture shows, and the last of the frames its name was read from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    zone_id: str
    name: Annotated[str, Field(min_length=1)]
    tier: Annotated[int, Field(ge=1, le=8)] | None
    learned_at: AwareDatetime
    run_id: str
    frame_id: int
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    """Of the least certain character in all the readings."""
    detector: str
    version: str


class ZoneStore(Protocol):
    def load(self) -> list[KnownZone]:
        """Every zone that can be read, in any order. Raises `OSError`."""
        ...

    def save(self, zone: KnownZone, record: ZoneRecord) -> None:
        """Add a zone's picture. Raises `OSError`."""
        ...


def zone_id_of(zone: KnownZone) -> str:
    """Readable, and different for every picture, e.g. `steppe-cross-1f0c93ab`."""
    slug = re.sub(r"[^a-z0-9]+", "-", zone.name.lower()).strip("-")
    return f"{slug}-{hashlib.sha256(zone.picture.tobytes()).hexdigest()[:8]}"


class ZoneFiles:
    """A `ZoneStore` in a directory."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def load(self) -> list[KnownZone]:
        """A pair that cannot be read is left where it is and named on the console."""
        found: list[KnownZone] = []
        for file in sorted(self._directory.glob("*.json")):
            try:
                record = ZoneRecord.model_validate_json(file.read_bytes())
                picture = load_line_picture(file.with_suffix(".png"))
            except (OSError, ValueError) as error:  # ValidationError is a ValueError
                print(f"warning: the zone picture {file} is left out: {error}", file=sys.stderr)
                continue
            found.append(KnownZone(record.name, record.tier, picture))
        return found

    def save(self, zone: KnownZone, record: ZoneRecord) -> None:
        ok, png = cv2.imencode(".png", zone.picture)
        if not ok:
            raise OSError(f"cannot encode the picture of {zone.name}")
        write_whole(self._directory / f"{record.zone_id}.png", png.tobytes())
        # The record last: a picture without one is never loaded.
        text = record.model_dump_json(indent=2)
        write_whole(self._directory / f"{record.zone_id}.json", text.encode("utf-8"))
