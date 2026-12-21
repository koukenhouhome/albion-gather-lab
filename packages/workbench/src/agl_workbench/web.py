"""The web application: the status page, the stop button and the MCP endpoint (ADR 0011).

Pages are rendered here from `WorkbenchStatus`; HTMX swaps in a fresh fragment every second. The
page has no control that clears the emergency stop, because no such request exists (decision 4).

The live page (`/live`, Issue #67) shows what the state tree concludes, once a second, through
`LiveMonitor`. It only reads: no snapshot is kept and no frame pinned.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from mcp.server.transport_security import TransportSecuritySettings
from starlette.routing import Route

from agl_contracts import Actor
from agl_workbench.config import HOST, WorkbenchConfig
from agl_workbench.live import LiveMonitor
from agl_workbench.mcp_tools import build_mcp
from agl_workbench.security import BearerToken, LocalOnly
from agl_workbench.service import Workbench
from agl_workbench.status import CaptureStatus, GameStatus, InputStatus, WorkbenchStatus

MCP_PATH: Final = "/mcp"
_HERE: Final = Path(__file__).parent


@dataclass(frozen=True, slots=True)
class Lamp:
    """One status lamp. `text` says what the colour says, for anyone who cannot tell colours."""

    name: str
    level: Literal["on", "off", "alert"]
    text: str


def lamps(status: WorkbenchStatus) -> list[Lamp]:
    """The five lamps of acceptance criterion 4, in page order."""
    return [
        _game_lamp(status.game),
        _window_lamp(status.game),
        _capture_lamp(status.capture, status.game),
        _lease_lamp(status.input),
        _stop_lamp(status.input),
    ]


def _game_lamp(game: GameStatus) -> Lamp:
    if game.window_found:
        return Lamp("游戏", "on", "正在运行")
    return Lamp("游戏", "off", "已启动，还没有窗口" if game.running else "没有运行")


def _window_lamp(game: GameStatus) -> Lamp:
    if game.foreground:
        return Lamp("窗口", "on", "在前台")
    return Lamp("窗口", "off", "已最小化" if game.minimized else "不在前台")


def _capture_lamp(capture: CaptureStatus, game: GameStatus) -> Lamp:
    if capture.running and game.minimized:
        return Lamp("截屏", "off", "窗口已最小化，没有新画面")
    if capture.running and capture.fps is None:
        return Lamp("截屏", "on", "刚开始截屏")
    if capture.fps is not None:
        # A capture that delivers nothing is a fault, not just "off".
        return Lamp("截屏", "on" if capture.fps > 0 else "alert", f"{capture.fps:.1f} FPS")
    if capture.last_error is not None:
        return Lamp("截屏", "alert", "启动失败")
    return Lamp("截屏", "off", "没有在截屏")


def _lease_lamp(control: InputStatus) -> Lamp:
    if control.lease_holder is None:
        return Lamp("输入租约", "off", "没有人持有")
    left = control.lease_left_s or 0.0
    return Lamp("输入租约", "on", f"{control.lease_holder.value} 持有，还剩 {left:.0f} 秒")


def _stop_lamp(control: InputStatus) -> Lamp:
    if not control.monitor_alive:
        return Lamp("急停", "alert", "按键监视没有运行，Pause 键无效，请重启工作台")
    if control.emergency_stopped:
        return Lamp("急停", "alert", "已急停，按 Pause 解除")
    return Lamp("急停", "on", "没有急停，按 Pause 可以急停")


def create_app(workbench: Workbench, config: WorkbenchConfig) -> LocalOnly:
    """The whole service as one ASGI app. Its lifespan starts and closes the workbench."""
    app = create_routes(workbench, config)
    return LocalOnly(app, config.hosts, config.origins)


def create_routes(workbench: Workbench, config: WorkbenchConfig) -> FastAPI:
    """The app without the `Host` and `Origin` checks; separate so tests can list its routes."""
    templates = Jinja2Templates(directory=_HERE / "templates")
    live = LiveMonitor(workbench)
    mcp = build_mcp(workbench)
    # Stateless: a restarted workbench serves clients that connected to the previous one.
    mcp_app = mcp.streamable_http_app(
        streamable_http_path=MCP_PATH,
        json_response=True,
        stateless_http=True,
        host=HOST,
        transport_security=TransportSecuritySettings(
            allowed_hosts=list(config.hosts), allowed_origins=list(config.origins)
        ),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        try:
            workbench.start()
            async with mcp.session_manager.run():
                yield
        finally:
            workbench.close()

    def render(request: Request, template: str) -> HTMLResponse:
        status = workbench.status()
        context = {"status": status, "lamps": lamps(status)}
        return templates.TemplateResponse(request, template, context)

    # Plain `def`: Win32 calls and locks block, so FastAPI runs these in its thread pool.
    def page(request: Request) -> Response:
        return render(request, "index.html")

    def fragment(request: Request) -> Response:
        return render(request, "status.html")

    def stop(request: Request) -> Response:
        workbench.emergency_stop(Actor.USER, "button on the status page")
        if request.headers.get("hx-request") == "true":
            return render(request, "status.html")
        return RedirectResponse("/", status_code=303)

    def live_page(request: Request) -> Response:
        return templates.TemplateResponse(request, "live.html", {"view": live.view()})

    def live_fragment(request: Request) -> Response:
        return templates.TemplateResponse(request, "live_state.html", {"view": live.view()})

    def live_thumb() -> Response:
        thumb = live.thumbnail()
        if thumb is None:
            return Response("no picture yet", status_code=404, media_type="text/plain")
        frame_id, jpeg = thumb
        return Response(jpeg, media_type="image/jpeg", headers={"x-frame-id": str(frame_id)})

    # No OpenAPI pages: they would load scripts from a CDN.
    app = FastAPI(title="agl workbench", lifespan=lifespan, openapi_url=None)
    app.add_api_route("/", page, methods=["GET"], response_model=None)
    app.add_api_route("/status", fragment, methods=["GET"], response_model=None)
    app.add_api_route("/emergency-stop", stop, methods=["POST"], response_model=None)
    app.add_api_route("/live", live_page, methods=["GET"], response_model=None)
    app.add_api_route("/live/state", live_fragment, methods=["GET"], response_model=None)
    app.add_api_route("/live/thumb.jpg", live_thumb, methods=["GET"], response_model=None)
    app.router.routes.append(Route(MCP_PATH, endpoint=BearerToken(mcp_app, config.token)))
    app.mount("/static", StaticFiles(directory=_HERE / "static"), name="static")
    return app
