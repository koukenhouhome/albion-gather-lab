"""The web application: the status page, the stop button and the MCP endpoint (ADR 0011).

Pages are rendered here from `WorkbenchStatus`; HTMX swaps in a fresh fragment every second. The
page has no control that clears the emergency stop, because no such request exists (decision 4).

The live page (`/live`, Issue #67) shows what the state tree concludes, once a second, through
`LiveMonitor`. It only reads: no snapshot is kept and no frame pinned.

Writes (Issue #68, ADR 0011 decision 4 as revised): starting and stopping a recording writes to
disk, so those requests need more than `LocalOnly`'s checks. A synchronizer token, drawn anew at
every start, is rendered into our page and sent back by HTMX in `X-AGL-CSRF` (`hx-headers`); other
sites cannot read our page, so they cannot know it. The request must also carry an `Origin`, and it
must be ours: `LocalOnly` lets requests without one through, for programs that are not browsers,
and those use the MCP tools instead. The stop button keeps needing neither: stopping is always
safe, and must work from a page whose token went stale.
"""

import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal
from urllib.parse import parse_qsl

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.routing import Route

from agl_contracts import Actor
from agl_workbench.config import HOST, WorkbenchConfig
from agl_workbench.live import LiveMonitor
from agl_workbench.mcp_tools import build_mcp
from agl_workbench.recorder import (
    DEFAULT_FPS,
    DEFAULT_MAX_MINUTES,
    DEFAULT_MIN_FREE_GB,
    DEFAULT_SOURCE,
    MAX_FPS,
    MAX_MINUTES,
    NO_TARGET,
    RecordingBusyError,
    RecordingError,
    RecordingParams,
    Via,
)
from agl_workbench.security import BearerToken, LocalOnly
from agl_workbench.service import Workbench
from agl_workbench.status import CaptureStatus, GameStatus, InputStatus, WorkbenchStatus

MCP_PATH: Final = "/mcp"
TOKEN_HEADER: Final = "x-agl-csrf"
"""Where our page sends its synchronizer token with every write request."""
_MAX_FORM_BYTES: Final = 4096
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


def recording_text(status: WorkbenchStatus) -> str:
    """One line on the status page about the recording, running or last."""
    recording = status.recording
    if (active := recording.active) is not None:
        return (
            f"正在录 {active.target}（{active.source}/{active.segment}），{active.frames_written} "
            f"帧，丢 {active.frames_dropped} 帧，已录 {active.elapsed_s:.0f} 秒 / 最长 "
            f"{active.max_duration_s // 60} 分钟"
        )
    if (last := recording.last) is not None:
        return (
            f"没有在录，上一段 {last.source}/{last.segment}（{last.target}）{last.frames_written} "
            f"帧，丢 {last.frames_dropped} 帧，停止原因 {last.stop_reason}"
        )
    return "没有在录"


def create_app(workbench: Workbench, config: WorkbenchConfig) -> LocalOnly:
    """The whole service as one ASGI app. Its lifespan starts and closes the workbench."""
    app = create_routes(workbench, config)
    return LocalOnly(app, config.hosts, config.origins)


def create_routes(workbench: Workbench, config: WorkbenchConfig) -> FastAPI:
    """The app without the `Host` and `Origin` checks; separate so tests can list its routes."""
    templates = Jinja2Templates(directory=_HERE / "templates")
    page_token = secrets.token_urlsafe(32)
    """The synchronizer token of this start; a page from an earlier start has a stale one."""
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
        context = {"status": status, "lamps": lamps(status), "recording": recording_text(status)}
        return templates.TemplateResponse(request, template, context)

    # Plain `def`: Win32 calls and locks block, so FastAPI runs these in its thread pool.
    def page(request: Request) -> Response:
        status = workbench.status()
        last = workbench.recorder.last_session()
        context = {
            "status": status,
            "lamps": lamps(status),
            "recording": recording_text(status),
            "page_token": page_token,
            "targets": workbench.recorder.targets,
            "no_target": NO_TARGET,
            "source": DEFAULT_SOURCE if last is None else last[0],
            "session": "" if last is None else last[1],
            "fps": DEFAULT_FPS,
            "max_fps": MAX_FPS,
            "max_minutes": DEFAULT_MAX_MINUTES,
            "max_max_minutes": MAX_MINUTES,
        }
        return templates.TemplateResponse(request, "index.html", context)

    def refused_write(request: Request) -> Response | None:
        """Why a write request is not from our own page, or None when it is."""
        origins = request.headers.getlist("origin")
        if len(origins) != 1 or origins[0].lower() not in config.origins:
            return answer(request, "拒绝：写操作只接受工作台自己页面发来的请求（缺少 Origin）", 403)
        given = request.headers.getlist(TOKEN_HEADER)
        if len(given) != 1 or not secrets.compare_digest(
            given[0].encode("utf-8"), page_token.encode("ascii")
        ):
            return answer(request, "拒绝：页面令牌不对。工作台重启过的话，请刷新页面再试", 403)
        return None

    def answer(request: Request, message: str, status_code: int = 200) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "recording_result.html", {"message": message}, status_code=status_code
        )

    async def start_recording(request: Request) -> Response:
        if (refusal := refused_write(request)) is not None:
            return refusal
        body = await request.body()
        if len(body) > _MAX_FORM_BYTES:
            return answer(request, "拒绝：表单太大", 413)
        form = dict(parse_qsl(body.decode("utf-8", errors="replace")))
        try:
            # Form values are text; the model turns "4" into 4.
            params = RecordingParams.model_validate(
                {
                    "target": form.get("target", ""),
                    "session": form.get("session", "").strip(),
                    "note": form.get("note"),
                    "source": form.get("source", "").strip() or DEFAULT_SOURCE,
                    "fps": form.get("fps") or DEFAULT_FPS,
                    "max_minutes": form.get("max_minutes") or DEFAULT_MAX_MINUTES,
                    "min_free_gb": DEFAULT_MIN_FREE_GB,
                }
            )
        except ValidationError as error:
            fields = "、".join(str(e["loc"][0]) for e in error.errors() if e["loc"])
            return answer(request, f"没有开始：这些项不对：{fields}", 422)
        try:
            segment = await run_in_threadpool(workbench.start_recording, params, Via.WEB)
        except RecordingBusyError as error:
            return answer(request, f"没有开始：{error}", 409)
        except RecordingError as error:
            return answer(request, f"没有开始：{error}", 422)
        return answer(request, f"已开始：{segment.directory}")

    async def stop_recording(request: Request) -> Response:
        if (refusal := refused_write(request)) is not None:
            return refusal
        try:
            segment = await run_in_threadpool(workbench.stop_recording, Via.WEB)
        except RecordingError as error:
            return answer(request, f"没有停止：{error}", 409)
        return answer(
            request,
            f"已停止：{segment.directory}，{segment.frames_written} 帧，丢 "
            f"{segment.frames_dropped} 帧",
        )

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
    app.add_api_route("/recording/start", start_recording, methods=["POST"], response_model=None)
    app.add_api_route("/recording/stop", stop_recording, methods=["POST"], response_model=None)
    app.add_api_route("/live", live_page, methods=["GET"], response_model=None)
    app.add_api_route("/live/state", live_fragment, methods=["GET"], response_model=None)
    app.add_api_route("/live/thumb.jpg", live_thumb, methods=["GET"], response_model=None)
    app.router.routes.append(Route(MCP_PATH, endpoint=BearerToken(mcp_app, config.token)))
    app.mount("/static", StaticFiles(directory=_HERE / "static"), name="static")
    return app
