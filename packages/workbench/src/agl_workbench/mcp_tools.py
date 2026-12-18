"""The MCP tools Claude sees: look, take a screenshot, stop (Issue #7), and act (Issue #27).

The input tools only build requests for `Workbench.act`, which hands them to the input layer's
`InputController`; nothing here sends input or calls Win32 (ADR 0004).

Adding a tool here changes what Claude can do. `tests/test_stop_boundary.py` lists the tools by
name and calls each one, so a new tool has to be added there on purpose.
"""

from typing import Annotated, Final

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field, ValidationError

from agl_contracts import Action, Actor
from agl_io.input import MAX_LEASE_S, LeaseDeniedError
from agl_workbench.hands import (
    DEFAULT_OBSERVE_MS,
    MAX_OBSERVE_MS,
    ActionArg,
    ActResult,
    StepsArg,
    hint_for,
    to_sequence,
    to_step_action,
)
from agl_workbench.screenshot import ImageFormat, Region, ScreenshotError
from agl_workbench.service import Workbench
from agl_workbench.status import InputStatus, WorkbenchStatus

SERVER_NAME: Final = "workbench"

_INSTRUCTIONS: Final = (
    "Development workbench for an Albion Online agent: observe the game, act in it, and stop. "
    "Coordinates are client-area pixels: (0, 0) is the top-left of the game picture. A whole "
    "screenshot's pixels are client pixels; for a screenshot of a region, add region.x and "
    "region.y to the image's pixel coordinates. Prefer a small screenshot region over the whole "
    "frame: it is sharper and cheaper. To act: take a screenshot, call acquire_input, then act or"
    " act_sequence with based_on_frame set to the screenshot's frame_id; give the lease back with"
    " release_input when done. Every safety check is enforced by the input layer; a refusal comes"
    " back as outcome 'rejected' with a reason and a hint. If the user's own input or the "
    "emergency stop took the lease away, stop and ask the user before acquiring it again."
)

type FrameId = Annotated[
    int,
    Field(
        ge=0,
        description="frame_id of the screenshot this decision is based on. Pixels around every "
        "point where a button goes down must not have changed since.",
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
        based_on_frame: FrameId,
        observe_after_ms: ObserveMs = DEFAULT_OBSERVE_MS,
    ) -> ActResult:
        """Do one input action in the game, then report frames before and after and where the
        picture changed.

        Needs the input lease (acquire_input). The result's outcome says whether it ran; a
        refusal has a reason and a hint, and nothing was sent."""
        return workbench.act(to_step_action(action), based_on_frame, observe_after_ms)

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
        based_on_frame: FrameId,
        observe_after_ms: ObserveMs = DEFAULT_OBSERVE_MS,
    ) -> ActResult:
        """Do a timed sequence of input actions, e.g. hold w from 0 ms and release it at 800 ms;
        then report as act does.

        The picture around every click is checked against based_on_frame once, before the first
        step; a later step is not checked again, while stop, lease, user input, foreground and
        client area are checked before every step. When an earlier step may change what a later
        click hits, use separate act calls with a new screenshot in between."""
        try:
            sequence: Action = to_sequence(steps)
        except ValidationError as error:
            raise ToolError(f"invalid sequence: {error}") from error
        return workbench.act(sequence, based_on_frame, observe_after_ms)

    server = MCPServer(name=SERVER_NAME, instructions=_INSTRUCTIONS, log_level="WARNING")
    server.add_tool(
        get_status, annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False)
    )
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
    for tool in (acquire_input, release_input):
        server.add_tool(tool, annotations=leasing)
    # A click or a key can discard an item or close a window in the game: not additive.
    acting = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    )
    for tool in (act, act_sequence):
        server.add_tool(tool, annotations=acting)
    return server
