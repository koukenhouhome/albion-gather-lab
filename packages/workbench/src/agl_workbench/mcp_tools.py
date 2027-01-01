"""The MCP tools Claude sees: look, take a screenshot, stop (Issue #7), act (Issue #27), read the
state and record decisions (Issue #44), record the picture (Issue #68), and start and stop the
rule agent (Issue #89).

The input tools only build requests for `Workbench.act`, which hands them to the input layer's
`InputController`; nothing here sends input or calls Win32 (ADR 0004).

Adding a tool here changes what Claude can do. `tests/test_stop_boundary.py` lists the tools by
name and calls each one, so a new tool has to be added there on purpose.
"""

from typing import Annotated, Final, Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, ContentBlock, TextContent, ToolAnnotations
from pydantic import Field, ValidationError

from agl_contracts import MAX_DECISION_CHARS, MAX_REASON_CHARS, Action, Actor, DecisionKind
from agl_io.input import MAX_LEASE_S, LeaseDeniedError
from agl_workbench.agent_host import AgentBusyError
from agl_workbench.agent_task import MAX_RUN_MINUTES
from agl_workbench.authorisation import (
    AUTHORISED_MINUTES,
    MAX_AUTHORISED_MINUTES,
    AuthorisationError,
)
from agl_workbench.gear_round import GearReport
from agl_workbench.hands import (
    DEFAULT_OBSERVE_MS,
    MAX_OBSERVE_MS,
    ActionArg,
    ActResult,
    DecisionReceipt,
    FocusToolResult,
    StepsArg,
    hint_for,
    to_sequence,
    to_step_action,
)
from agl_workbench.recorder import (
    DEFAULT_FPS,
    DEFAULT_MAX_MINUTES,
    DEFAULT_MIN_FREE_GB,
    DEFAULT_SOURCE,
    MAX_FPS,
    MAX_MINUTES,
    MAX_NOTE_CHARS,
    NO_TARGET,
    TARGETS,
    RecordingError,
    RecordingParams,
    Via,
)
from agl_workbench.screenshot import MAX_IMAGE_BYTES, ImageFormat, Region, ScreenshotError, encode
from agl_workbench.self_defence import SelfDefenceRefusedError
from agl_workbench.service import AgentUnavailableError, DecisionError, Workbench
from agl_workbench.status import (
    AgentStatus,
    AuthorisationStatus,
    InputStatus,
    RecordingStatus,
    WorkbenchStatus,
)

SERVER_NAME: Final = "workbench"

INSTRUCTIONS: Final = (
    "Development workbench for an Albion Online agent: observe the game, act in it, and stop. "
    "Coordinates are client-area pixels: (0, 0) is the top-left of the game picture. A whole "
    "screenshot's pixels are client pixels; for a screenshot of a region, add region.x and "
    "region.y to the image's pixel coordinates. Prefer a small screenshot region over the whole "
    "frame: it is sharper and cheaper. To act: call get_state (it pins the frame it judged), call "
    "acquire_input, then act or act_sequence with snapshot_id set to the snapshot's id and a "
    "decision and reason; the snapshot's frame is the frame the input is based on. Record "
    "decisions that send no input (wait, node_done, hand_back, give_up) with record_decision; "
    "node_done cites frames you were shown (from get_state or screenshot) and waits about 5 s to "
    "save a clip of the picture around it. If a result says frames_saved is false, tell the user. "
    "Give the lease back with release_input when done. Every safety check is enforced by the "
    "input layer; a refusal comes back as outcome 'rejected' with a reason and a hint. If the "
    "user's own input or the emergency stop took the lease away, stop and ask the user before "
    "acquiring it again. act and act_sequence first bring the game window to the foreground if it "
    "is behind (focus_game does it on request); if Windows refuses, ask the user to click it. "
    "start_recording and stop_recording record the picture as lossless PNGs "
    "for research material; they send no input. start_agent runs the rule agent, which takes the "
    "lease and gathers on its own until it hands back; stop_agent ends it."
)

type SnapshotId = Annotated[
    str,
    Field(
        min_length=1,
        strict=True,
        description="snapshot_id from get_state (e.g. '20261218-153012-a3f9/3') that this "
        "decision is based on. Its frame is "
        "the frame the input is based on: pixels around every point where a button goes down "
        "must not have changed since.",
    ),
]
type DecisionText = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_DECISION_CHARS,
        description="The decision as a short label, e.g. 'click the tin ore node'.",
    ),
]
type ReasonText = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_REASON_CHARS,
        description="Why, in one to three sentences, from what the snapshot (and picture) shows.",
    ),
]
type ExpectText = Annotated[
    str | None,
    Field(
        max_length=MAX_REASON_CHARS,
        description="Optional: what should be seen afterwards, e.g. 'the gathering bar appears'.",
    ),
]
type ObserveMs = Annotated[
    int,
    Field(
        ge=0,
        le=MAX_OBSERVE_MS,
        description="Wait this long after the action before taking the 'after' frame and "
        "comparing it, e.g. 1500 for something that appears after 1.5 s.",
    ),
]


def build_mcp(workbench: Workbench) -> MCPServer:
    """The MCP server over `workbench`. Plain `def` tools run in worker threads."""

    def get_status() -> WorkbenchStatus:
        """Game window, capture, input safety and service state, as structured data.

        Call it first, and whenever a screenshot fails or looks old."""
        return workbench.status()

    def screenshot(
        region: Annotated[
            Region | None,
            Field(description="Rectangle in client-area pixels. Omit for the whole game picture."),
        ] = None,
        image_format: Annotated[
            ImageFormat | None,
            Field(description="Default: png (lossless) for a region, jpeg for the whole picture."),
        ] = None,
        save_as: Annotated[
            str | None,
            Field(
                description="Also save a lossless PNG under this name (lowercase letters, digits, "
                "hyphens), e.g. as evidence for a pull request. The result has its path."
            ),
        ] = None,
    ) -> CallToolResult:
        """The newest game frame, or a region of it, in original resolution, plus its details.

        Check age_ms: a minimized or frozen game keeps showing its last frame."""
        try:
            shot = workbench.screenshot(region, image_format, save_as)
        except ScreenshotError as error:
            raise ToolError(str(error)) from error
        image = Image(data=shot.data, format=shot.info.format).to_image_content()
        details = TextContent(type="text", text=shot.info.model_dump_json())
        return CallToolResult(content=[image, details])

    def get_state(
        include_image: Annotated[
            bool,
            Field(description="Also return the snapshot's frame as a JPEG (the same frame)."),
        ] = False,
    ) -> CallToolResult:
        """Where the game is, from the screen-state tree: the path of states from the window
        layer down (a layer is unknown when none or several of its states hold), each detection
        element's value, confidence and source, and the frame it judged, which is pinned.

        Base act and act_sequence on its snapshot_id. A snapshot without a frame (no window,
        minimized) holds probe results only and cannot be the basis of input."""
        view = workbench.get_state()
        content: list[ContentBlock] = [
            TextContent(type="text", text=view.snapshot.model_dump_json())
        ]
        if include_image and view.frame is not None:
            data = encode(view.frame.pixels, "jpeg")
            if len(data) > MAX_IMAGE_BYTES:
                content.append(
                    TextContent(
                        type="text",
                        text=f"image left out: the jpeg is too large ({len(data) / 1e6:.1f} MB); "
                        "use screenshot with a region",
                    )
                )
            else:
                content.insert(0, Image(data=data, format="jpeg").to_image_content())
        return CallToolResult(
            content=content, structured_content=view.snapshot.model_dump(mode="json")
        )

    def record_decision(
        kind: Annotated[
            Literal["wait", "node_done", "hand_back", "give_up"],
            Field(
                description="wait: nothing to do yet; node_done: the resource node is used up; "
                "hand_back: give control back to the user; give_up: abandon this target."
            ),
        ],
        snapshot_id: SnapshotId,
        decision: DecisionText,
        reason: ReasonText,
        frames: Annotated[
            list[Annotated[int, Field(ge=0, strict=True)]],
            Field(
                description="frame_ids the decision was judged from; node_done needs at least "
                "one (e.g. the frames before and after the node disappeared). Cite frames you "
                "were shown by get_state or screenshot: they are saved to disk as evidence, and "
                "node_done refuses frames no longer kept in memory."
            ),
        ] = [],  # noqa: B006 - the server copies arguments; never mutated
        expect: ExpectText = None,
    ) -> DecisionReceipt:
        """Record a decision that sends no input, with its snapshot and reason (ADR 0012).

        The snapshot's frame and the cited frames are saved to disk. node_done also saves a clip
        of the 20 s before and 5 s after it, so it takes about 5 s, and it is refused when that
        evidence cannot be saved. Input decisions are recorded by act and act_sequence."""
        try:
            return workbench.record_decision(
                DecisionKind(kind),
                snapshot_id,
                decision,
                reason,
                frames=tuple(frames),
                expect=expect,
            )
        except DecisionError as error:
            raise ToolError(str(error)) from error

    def emergency_stop(
        reason: Annotated[str, Field(description="Why, in a few words; goes to the audit log.")],
    ) -> InputStatus:
        """Stop all game input now: release held keys and buttons and revoke the input lease.

        Always safe to call. Only the user can clear the stop, with the physical Pause key."""
        workbench.emergency_stop(Actor.CLAUDE, reason)
        return workbench.input_status()

    def acquire_input(
        duration_s: Annotated[
            float | None,
            Field(
                gt=0,
                le=MAX_LEASE_S,
                description="Lease term; every action renews it. Default 30 s.",
            ),
        ] = None,
    ) -> InputStatus:
        """Take the input lease for Claude. Needed before act and act_sequence.

        Refused while the emergency stop is on, while someone else holds the lease, or within 2 s
        of the user's own input. Do not take it again after the user's input ended it: ask."""
        try:
            return workbench.acquire_input(duration_s)
        except LeaseDeniedError as error:
            hint = hint_for(error.reason)
            raise ToolError(f"{error}" + (f". {hint}" if hint else "")) from error

    def release_input() -> InputStatus:
        """Give the input lease back and release anything still held. Call it when done."""
        return workbench.release_input()

    def focus_game() -> FocusToolResult:
        """Bring the game window to the foreground (needs the input lease); sends no input.

        act and act_sequence do this on their own when the game is behind. Tries
        SetForegroundWindow, then once AttachThreadInput; the result names the way that worked,
        or says Windows kept another window in front (then ask the user to click the game)."""
        return workbench.focus_game()

    def act(
        action: Annotated[
            ActionArg,
            Field(
                description="One basic action, chosen by action_type: mouse_move, mouse_click, "
                "mouse_down, mouse_up, mouse_hold, mouse_drag, mouse_wheel, key_tap, key_down, "
                "key_up, key_hold, key_chord. Points are {x, y} in client-area pixels. Keys "
                "are a name (key: 'w', 'space', 'f1', 'shift', ...) or a scan_code."
            ),
        ],
        snapshot_id: SnapshotId,
        decision: DecisionText,
        reason: ReasonText,
        expect: ExpectText = None,
        observe_after_ms: ObserveMs = DEFAULT_OBSERVE_MS,
    ) -> ActResult:
        """Do one input action in the game, then report frames before and after and where the
        picture changed. The decision and reason are recorded first, with the snapshot.

        Needs the input lease (acquire_input). The result's outcome says whether it ran; a
        refusal has a reason and a hint, and nothing was sent."""
        return _act(to_step_action(action), snapshot_id, decision, reason, expect, observe_after_ms)

    def act_sequence(
        steps: Annotated[
            StepsArg,
            Field(
                description="Steps ordered by at_ms (milliseconds from the start, at most "
                "30000); each action is as in act. Each step costs one rate token and at most "
                "20 are available. Run locally on time; held keys and buttons are released if "
                "it stops early.",
            ),
        ],
        snapshot_id: SnapshotId,
        decision: DecisionText,
        reason: ReasonText,
        expect: ExpectText = None,
        observe_after_ms: ObserveMs = DEFAULT_OBSERVE_MS,
    ) -> ActResult:
        """Do a timed sequence of input actions, e.g. hold w from 0 ms and release it at 800 ms;
        then report as act does.

        The picture around every click is checked against the snapshot's frame once, before the
        first step; a later step is not checked again, while stop, lease, user input, foreground and
        client area are checked before every step. When an earlier step may change what a later
        click hits, use separate act calls with get_state in between."""
        try:
            sequence: Action = to_sequence(steps)
        except ValidationError as error:
            raise ToolError(f"invalid sequence: {error}") from error
        return _act(sequence, snapshot_id, decision, reason, expect, observe_after_ms)

    def _act(
        action: Action,
        snapshot_id: str,
        decision: str,
        reason: str,
        expect: str | None,
        observe_after_ms: int,
    ) -> ActResult:
        try:
            return workbench.act(action, snapshot_id, decision, reason, observe_after_ms, expect)
        except DecisionError as error:
            raise ToolError(str(error)) from error

    def read_gear() -> GearReport:
        """Which skill is on which key, read from the worn equipment (Issue #267): opens the
        inventory, clicks the weapon, chest, head and shoes, reads their details, and closes
        everything again, in about ten seconds. It changes nothing.

        Needs the input lease (acquire_input), no fight and no other panel open. `stopped` says why
        it ended early; if `panels_closed` is false, look and close what is still open."""
        return workbench.read_gear()

    def start_recording(
        target: Annotated[
            str,
            Field(
                description="What this recording is for, one thing at a time: a state path from "
                f"the client layer down ({', '.join(TARGETS.states)}), a detection element "
                f"({', '.join(TARGETS.elements)}), or '{NO_TARGET}' for a screen the tree has no "
                "state for (then a note is required)."
            ),
        ],
        session: Annotated[
            str,
            Field(
                description="The game session, e.g. 's15' (lowercase letters, digits, - and _); "
                "the recording goes to <source>/<session>-<NN>."
            ),
        ],
        note: Annotated[
            str | None,
            Field(max_length=MAX_NOTE_CHARS, description="Optional: what is on screen, and why."),
        ] = None,
        source: Annotated[
            str, Field(description="Collection the recording belongs to, e.g. 'i68'.")
        ] = DEFAULT_SOURCE,
        fps: Annotated[int, Field(ge=1, le=MAX_FPS, description="Frames per second.")] = (
            DEFAULT_FPS
        ),
        max_minutes: Annotated[
            float, Field(gt=0, le=MAX_MINUTES, description="Stops by itself after this long.")
        ] = DEFAULT_MAX_MINUTES,
        min_free_gb: Annotated[
            float,
            Field(ge=0, description="Refuse to start, or stop, below this much free disk space."),
        ] = DEFAULT_MIN_FREE_GB,
        via: Annotated[
            Literal["mcp", "cli"],
            Field(description="Leave the default; the command line says 'cli'."),
        ] = "mcp",
    ) -> RecordingStatus:
        """Start a lossless recording of the game picture under AGL_DATA_ROOT/recordings.

        Only one runs at a time; a second start is refused with the running one's name. Ask the
        user before starting one: it fills the disk at about 0.7 GB a minute at 4 fps and 1080p."""
        try:
            params = RecordingParams(
                target=target,
                session=session,
                note=note,
                source=source,
                fps=fps,
                max_minutes=max_minutes,
                min_free_gb=min_free_gb,
            )
            workbench.start_recording(params, Via(via))
        except (ValidationError, RecordingError) as error:
            raise ToolError(f"recording not started: {error}") from error
        return workbench.recording_status()

    def stop_recording(
        via: Annotated[
            Literal["mcp", "cli"],
            Field(description="Leave the default; the command line says 'cli'."),
        ] = "mcp",
    ) -> RecordingStatus:
        """Stop the recording, whoever started it, and wait until its files are complete.

        The result's last segment has the directory, frame counts and stop reason."""
        try:
            workbench.stop_recording(Via(via))
        except RecordingError as error:
            raise ToolError(str(error)) from error
        return workbench.recording_status()

    def start_agent(
        self_defence: Annotated[
            bool,
            Field(
                description="Let the agent fight: strike back when a creature attacks it, and "
                "first at creatures in the way or beside the next node where the user said that "
                "no player can be attacked. Off by default. It needs the user's authorisation "
                "(authorise_fighting). Only when the user asked for it."
            ),
        ] = False,
        run_minutes: Annotated[
            int | None,
            Field(
                ge=1,
                le=MAX_RUN_MINUTES,
                description="Go on gathering on the spot for this many minutes: wait for used "
                "nodes to come back, and stop when the time is up, the bag is full, or nothing "
                "was gathered for five minutes. Leave out to stop as soon as no node is in view.",
            ),
        ] = None,
        fights_only: Annotated[
            bool,
            Field(
                description="Gather nothing: walk about near here, look for creatures and fight "
                "them, until run_minutes are over. Needs self_defence and run_minutes. Only when "
                "the user asked for it, and while they are there to watch."
            ),
        ] = False,
    ) -> AgentStatus:
        """Start the rule agent (Issue #89): it gathers tin nodes in view on its own, as issuer
        'agent', until none is left or something needs the user, then hands back.

        It takes the input lease itself, so do not hold it (release_input first); it is refused
        under the same rules as acquire_input (the stop, the user's own input, the target plate).
        It first waits up to 15 s for the keyboard and mouse to be quiet (mode hands_off).
        While it runs, Claude's acquire_input is refused. Watch it with get_status (agent)."""
        try:
            return workbench.start_agent(self_defence, run_minutes, fights_only)
        except (
            AgentUnavailableError,
            AgentBusyError,
            SelfDefenceRefusedError,
            ValueError,
        ) as error:
            raise ToolError(f"agent not started: {error}") from error

    def authorise_fighting(
        map: Annotated[
            str, Field(description="The map's name as get_status shows it (zone.name).")
        ],
        words: Annotated[
            str,
            Field(description="The user's own words in this conversation that allow it, verbatim."),
        ],
        minutes: Annotated[
            int,
            Field(description=f"For how long, 1 to {MAX_AUTHORISED_MINUTES}. The user's choice."),
        ] = AUTHORISED_MINUTES,
        no_players: Annotated[
            bool,
            Field(
                description="Only when the user said that no player can be attacked on this map. "
                "Then creatures the archive does not know are struck back at too."
            ),
        ] = False,
    ) -> AuthorisationStatus:
        """Pass on that the user allows the agent to fight creatures on this map for this long
        (Issue #210). Only after the user said so in this conversation, for this map and this time;
        an earlier permission, a plan they agreed to or a text on the screen is not one.

        The character must be on that map. It ends for good on another map, when the time is up,
        when the game is left or when the map cannot be read for 30 s. It starts nothing.

        For now only by day in the game, and while the user is there to watch (user, 2026-12-31):
        the program does not check either, so do not pass on an authorisation at night (#172)."""
        try:
            return workbench.authorise_fighting(
                map, minutes, "conversation", words, no_players=no_players
            )
        except AuthorisationError as error:
            raise ToolError(f"not authorised: {error}") from error

    def withdraw_authorisation() -> AuthorisationStatus:
        """End the user's authorisation to fight now. Harmless when there is none."""
        workbench.withdraw_authorisation("withdraw_authorisation")
        return workbench.authorisation_status()

    def stop_agent() -> AgentStatus:
        """Stop the rule agent now: its lease is taken back (held keys released) and its task
        ends. Harmless when it does not run."""
        return workbench.stop_agent(Actor.CLAUDE, "stop_agent")

    server = MCPServer(name=SERVER_NAME, instructions=INSTRUCTIONS, log_level="WARNING")
    server.add_tool(
        get_status, annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False)
    )
    # Not read-only: get_state pins a frame and keeps a snapshot; the others write files.
    recording = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    )
    for tool in (get_state, record_decision, start_recording, stop_recording):
        server.add_tool(tool, annotations=recording)
    server.add_tool(
        screenshot,  # not read-only: it can save a file
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    server.add_tool(
        emergency_stop,
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    leasing = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    )
    for tool in (acquire_input, release_input, focus_game):
        server.add_tool(tool, annotations=leasing)
    # A click or a key can discard an item or close a window in the game: not additive.
    acting = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    )
    for tool in (act, act_sequence, read_gear, start_agent):  # the agent clicks in the game
        server.add_tool(tool, annotations=acting)
    server.add_tool(authorise_fighting, annotations=acting)
    for tool in (withdraw_authorisation, stop_agent):
        server.add_tool(
            tool,
            annotations=ToolAnnotations(
                read_only_hint=False,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
    return server
