"""The MCP tools Claude sees (Issue #7): look, take a screenshot, and stop. Nothing sends input.

Adding a tool here changes what Claude can do. `tests/test_stop_boundary.py` lists the tools by
name and calls each one, so a new tool has to be added there on purpose.
"""

from typing import Annotated, Final

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from agl_contracts import Actor
from agl_workbench.screenshot import ImageFormat, Region, ScreenshotError
from agl_workbench.service import Workbench
from agl_workbench.status import InputStatus, WorkbenchStatus

SERVER_NAME: Final = "workbench"

_INSTRUCTIONS: Final = (
    "Development workbench for an Albion Online agent. These tools only observe the game, plus "
    "an emergency stop. Coordinates are client-area pixels: (0, 0) is the top-left of the game "
    "picture. Prefer a small region over the whole frame: it is sharper and cheaper."
)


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
    return server
