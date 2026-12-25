"""The knowledge base (`/knowledge/...`, Issue #155): the facts about the game the agent knows.

Its pages extend `knowledge_base.html`, which shows `TABS`. A new page adds its tab here and its
route in `add_knowledge_routes`; the other pages stay as they are.

Everything here only reads. `archive.view` reads the database and `zone_view` the pictures of the
maps (Issue #158); `FrameFinder` finds the picture of the moment a record is about, among the saved
frames and the recordings.
"""

import re
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.templating import Jinja2Templates

from agl_agent.zone import CONFIRM_LOOKS, LEARN_SCENES
from agl_workbench.archive.view import (
    GOAL,
    ArchiveUnreadableError,
    Monster,
    picture_file,
    read_archive,
    read_characters,
    read_maps,
    read_names,
    readable_files,
    steps,
)
from agl_workbench.config import WorkbenchConfig
from agl_workbench.frames import SAFE_ID, scan_run
from agl_workbench.recorder import RECORDING_FILE, RecordingManifest
from agl_workbench.recordings import read_frames
from agl_workbench.service import Workbench
from agl_workbench.status import Segment
from agl_workbench.zone_view import map_list, picture_png, read_pictures

MONSTERS_PATH: Final = "/knowledge/monsters"
MAPS_PATH: Final = "/knowledge/maps"
CHARACTER_PATH: Final = "/knowledge/character"
DOCS_URL: Final = "https://github.com/koukenhouhome/albion-gather-lab/blob/main/docs"
"""Linked to, never loaded: our pages request nothing from outside (ADR 0011, decision 3)."""
_NUMBER: Final = re.compile(r"[0-9]{1,12}")
_SAVED_FOREVER: Final = {"cache-control": "private, max-age=31536000, immutable"}
"""A picture is named after its content, so its address never shows another one."""


@dataclass(frozen=True, slots=True)
class Tab:
    path: str
    label: str


TABS: Final = (
    Tab(MONSTERS_PATH, "怪物"),
    Tab(MAPS_PATH, "地图"),
    Tab(CHARACTER_PATH, "自己的角色"),
)
"""The pages that exist, in order; the first is where the top navigation leads."""


@dataclass(frozen=True, slots=True)
class Proof:
    """Where to see a moment."""

    text: str
    href: str | None


@dataclass(frozen=True, slots=True)
class _Recorded:
    name: str
    """`<source>/<segment>`."""
    frame_ids: list[int]
    places: list[int]
    """The place of each frame in the recording, from 1."""


class FrameFinder:
    """Looks for frames on the disk; made for one request, and reads each file once."""

    def __init__(self, config: WorkbenchConfig, run_id: str, active: Segment | None) -> None:
        """`active` is the recording in progress, of the run `run_id`: its `recording.json` must not
        be opened (`recordings` says why)."""
        self._config = config
        self._run_id = run_id
        self._active = None if active is None else Path(active.directory)
        self._saved: dict[str, set[int]] = {}
        self._directories: dict[str, list[Path]] | None = None
        self._recorded: dict[str, list[_Recorded]] = {}

    def find(self, run_id: str, frame_id: int) -> Proof:
        if frame_id in self._saved_frames(run_id):
            return Proof(f"帧 #{frame_id}", f"/frames/{run_id}/{frame_id}")
        for recording in self._recordings(run_id):
            ids = recording.frame_ids
            if not ids or not ids[0] <= frame_id <= ids[-1]:
                continue
            after = bisect_left(ids, frame_id)
            nearest = min(
                (i for i in (after - 1, after) if 0 <= i < len(ids)),
                key=lambda i: abs(ids[i] - frame_id),
            )
            place = recording.places[nearest]
            about = "" if ids[nearest] == frame_id else "（离它最近的一帧）"
            return Proof(
                f"录像 {recording.name} 第 {place} 帧{about}",
                f"/recordings/{recording.name}/{place}",
            )
        imported = run_id.removeprefix("recording-")
        if imported != run_id:
            return Proof(f"来自录像 {imported}，录像不在了", None)
        return Proof(f"帧 #{frame_id}，没有存帧，也没有录像", None)

    def _saved_frames(self, run_id: str) -> set[int]:
        if run_id not in self._saved:
            found: set[int] = set()
            if SAFE_ID.fullmatch(run_id):
                try:
                    run = scan_run(self._config.frames_dir, run_id, self._config.flags_dir)
                    found = {frame.frame_id for frame in run.frames}
                except OSError:  # only this link is lost
                    found = set()
            self._saved[run_id] = found
        return self._saved[run_id]

    def _recordings(self, run_id: str) -> list[_Recorded]:
        if run_id not in self._recorded:
            if self._directories is None:
                self._directories = self._by_run()
            self._recorded[run_id] = [
                _recorded(directory) for directory in self._directories.get(run_id, ())
            ]
        return self._recorded[run_id]

    def _by_run(self) -> dict[str, list[Path]]:
        """The recordings of every run, whose names a URL can hold."""
        found: dict[str, list[Path]] = {}
        try:
            directories = sorted(self._config.recordings_dir.glob("*/*/"))
        except OSError:
            return found
        for directory in directories:
            names = (directory.parent.name, directory.name)
            if all(SAFE_ID.fullmatch(name) for name in names):
                run_id = self._run_of(directory)
                if run_id is not None:
                    found.setdefault(run_id, []).append(directory)
        return found

    def _run_of(self, directory: Path) -> str | None:
        """As `archive.importer` names it."""
        if directory == self._active:
            return self._run_id
        try:
            data = (directory / RECORDING_FILE).read_bytes()
            return RecordingManifest.model_validate_json(data).run_id
        except FileNotFoundError:
            return f"recording-{directory.parent.name}-{directory.name}"
        except OSError, ValueError:
            return None


def _recorded(directory: Path) -> _Recorded:
    frames = sorted(
        (frame.frame_id, frame.index)
        for frame in read_frames(directory)
        if frame.frame_id is not None
    )
    return _Recorded(
        f"{directory.parent.name}/{directory.name}",
        [frame_id for frame_id, _ in frames],
        [place for _, place in frames],
    )


def stop_health(max_hp: int, share: float) -> int:
    """The most health at which the counterattack rules stop; they compare in the same way
    (`agl_agent.policy.fight`)."""
    return next(hp for hp in range(max_hp, -1, -1) if hp / max_hp < share)


def add_knowledge_routes(
    app: FastAPI,
    workbench: Workbench,
    config: WorkbenchConfig,
    templates: Jinja2Templates,
    shell: Callable[[Request], dict[str, Any]],
) -> None:
    """`shell` gives what `base.html` needs on every page."""

    def knowledge(request: Request, tab: str) -> dict[str, Any]:
        return {
            **shell(request),
            "current": TABS[0].path,  # every page here belongs to the one item in the navigation
            "tabs": TABS,
            "tab": tab,
            "docs": DOCS_URL,
        }

    def finder() -> FrameFinder:
        return FrameFinder(config, workbench.run_id, workbench.recording_status().active)

    # Plain `def`: these read the disk, so FastAPI runs them in its thread pool.
    def monsters_page(request: Request) -> Response:
        context = knowledge(request, MONSTERS_PATH)
        try:
            archive = read_archive(readable_files(workbench.database))
        except ArchiveUnreadableError as error:
            context |= {"unreadable": str(error)}
            return templates.TemplateResponse(request, "monsters.html", context)
        show_merged = request.query_params.get("merged") == "1"
        shown = [m for m in archive.monsters if show_merged or m.status != "merged"]
        frames = finder()

        def seen(monster: Monster) -> tuple[Proof, Proof] | None:
            """The first and the last time."""
            if not monster.encounters:
                return None
            first, last = monster.encounters[0], monster.encounters[-1]
            return (
                frames.find(first.run_id, first.first_frame),
                frames.find(last.run_id, last.last_frame),
            )

        context |= {
            "archive": archive,
            "rows": [(monster, seen(monster)) for monster in shown],
            "show_merged": show_merged,
            "steps": steps(),
            "goal": GOAL,
        }
        return templates.TemplateResponse(request, "monsters.html", context)

    def monster_page(request: Request, monster_id: str) -> Response:
        if _NUMBER.fullmatch(monster_id) is None:
            return Response("no such creature", status_code=404, media_type="text/plain")
        number = int(monster_id)
        context = knowledge(request, MONSTERS_PATH)
        try:
            files = readable_files(workbench.database)
            archive, readings = read_archive(files), read_names(files, number)
        except ArchiveUnreadableError as error:
            context |= {"unreadable": str(error)}
            return templates.TemplateResponse(request, "monster.html", context)
        monster = archive.find(number)
        if monster is None:
            return Response("no such creature", status_code=404, media_type="text/plain")
        frames = finder()
        context |= {
            "archive": archive,
            "monster": monster,
            "readings": readings,
            "encounters": [
                (encounter, frames.find(encounter.run_id, encounter.first_frame))
                for encounter in reversed(monster.encounters)
            ],
        }
        return templates.TemplateResponse(request, "monster.html", context)

    def maps_page(request: Request) -> Response:
        """Without the database the pictures and the list of allowed maps are still shown."""
        archive, rows, problem = None, None, None
        try:
            files = readable_files(workbench.database)
            archive, rows = read_archive(files), read_maps(files)
        except ArchiveUnreadableError as error:
            problem = str(error)
        frames = finder()
        kept = read_pictures(config.zones_dir)
        context = knowledge(request, MAPS_PATH) | {
            "database_problem": problem,
            "maps": map_list(kept, rows, archive),
            "proofs": {
                picture.zone_id: frames.find(picture.record.run_id, picture.record.frame_id)
                for picture in kept.pictures
                if picture.record is not None
            },
            "confirm_looks": CONFIRM_LOOKS,
            "learn_scenes": LEARN_SCENES,
        }
        return templates.TemplateResponse(request, "maps.html", context)

    def character_page(request: Request) -> Response:
        context = knowledge(request, CHARACTER_PATH)
        try:
            characters = read_characters(readable_files(workbench.database))
        except ArchiveUnreadableError as error:
            context |= {"unreadable": str(error)}
            return templates.TemplateResponse(request, "character.html", context)
        share = workbench.settings.fight.min_health
        context |= {
            "characters": characters,
            "share": share,
            "stop_health": stop_health,
        }
        return templates.TemplateResponse(request, "character.html", context)

    def zone_picture(zone_id: str) -> Response:
        png = picture_png(config.zones_dir, zone_id)
        if png is None:
            return Response("no such picture", status_code=404, media_type="text/plain")
        return Response(png, media_type="image/png", headers={"cache-control": "no-cache"})

    def picture(sha256: str) -> Response:
        try:
            path = picture_file(readable_files(workbench.database), sha256)
        except ArchiveUnreadableError:
            path = None
        if path is None:
            return Response("no such picture", status_code=404, media_type="text/plain")
        return FileResponse(path, media_type="image/png", headers=_SAVED_FOREVER)

    for path, endpoint in (
        (MONSTERS_PATH, monsters_page),
        (f"{MONSTERS_PATH}/{{monster_id}}", monster_page),
        ("/knowledge/images/{sha256}", picture),
        (MAPS_PATH, maps_page),
        ("/knowledge/zones/{zone_id}", zone_picture),
        (CHARACTER_PATH, character_page),
    ):
        app.add_api_route(path, endpoint, methods=["GET"], response_model=None)
