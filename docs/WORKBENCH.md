# 工作台

工作台是本机上的一个常驻服务：Claude 通过 MCP 工具看游戏，用户通过网页看状态。现在只有“眼睛”和急停（Issue #7），输入工具在 Issue #27。设计理由见 ADR 0004、0005、0010 和 0011。

## 第一次使用：设置令牌

MCP 端点要求一个本机令牌，放在用户环境变量 `AGL_WORKBENCH_TOKEN` 里，不进仓库。下面的命令生成一个随机令牌并保存，不会显示它：

```powershell
[Environment]::SetEnvironmentVariable('AGL_WORKBENCH_TOKEN', [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32)), 'User')
```

然后重启终端和 Claude 桌面应用：已经在运行的程序看不到新的环境变量。数据目录 `AGL_DATA_ROOT` 也要设置好（ADR 0006）。

## 启动和停止

在仓库（或某个工作树）的目录里运行，用 Ctrl+C 停止：

```powershell
uv run python -m agl_workbench
```

- 状态页：<http://127.0.0.1:18765>
- 在 Claude 桌面应用的浏览器面板里：`.claude/launch.json` 有两项，`workbench` 启动工作台并打开页面，`workbench-running` 只打开已经在运行的工作台。
- 同一时间只能运行一个工作台，第二个会报错退出。
- 游戏窗口出现后自动开始截屏，消失后自动停止。截屏期间游戏四周有黄框，Windows 10 上关不掉（ADR 0010）。

## 急停

- **工作台每次启动都处于急停状态**，按一次物理 `Pause` 键解除；再按一次又会急停。
- 网页上的“紧急停止”按钮和 MCP 工具 `emergency_stop` 只能触发急停。网页和 Claude 都不能解除，程序注入的 `Pause` 键也不行。

## MCP 工具

| 工具             | 作用                                                                                                                                                 |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `get_status`     | 游戏窗口、截屏、输入安全和服务的状态                                                                                                                 |
| `screenshot`     | 最新一帧，原分辨率。`region` 指定区域（客户区像素），返回 PNG；不指定时返回整个画面的 JPEG。`save_as` 另存一份无损 PNG，返回里的 `saved_path` 是路径 |
| `emergency_stop` | 触发急停，理由写进审计日志                                                                                                                           |

- 截图存在 `AGL_DATA_ROOT\screenshots\`，文件名是“时间-帧编号-名字.png”。
- 帧编号只在工作台的一次运行里唯一，重启后重新计数。
- 三个工具在 `.claude/settings.json` 里逐个放行。新增工具时不会自动放行。

### 连接

`.mcp.json` 注册了工作台。**先启动工作台，再开 Claude 会话。** 2026-12-17 用 Claude Code 2.1.319 实测：

| 情况                       | 结果                                                                                  |
| -------------------------- | ------------------------------------------------------------------------------------- |
| 会话开始时工作台已经在运行 | 连接成功，三个工具都在                                                                |
| 会话开始时工作台没有运行   | 状态是 `failed`，没有工具。启动工作台以后，在会话里打开 `/mcp` 重新连接，或者开新会话 |
| 令牌不对                   | 状态是 `failed`，没有工具                                                             |
| 连接之后工作台重启         | 用 MCP 官方客户端实测：不用重新连接，下一次调用照常成功                               |

“打开 `/mcp` 重新连接”这一步来自 Claude Code 的文档，还没有实测。第一次在某个目录里使用时，Claude Code 可能会先请你批准这个 MCP 服务。

## 常见问题

- **`AGL_WORKBENCH_TOKEN is not set`**：按上面设置令牌，再重启终端或 Claude 桌面应用。
- **`cannot listen on 127.0.0.1:18765`**：已经有一个工作台在运行，或者端口被 Windows 保留（错误码 10013）。用 `netsh interface ipv4 show excludedportrange tcp` 查看保留的端口段。
- **截图的 `age_ms` 很大**：游戏最小化或者卡住了，返回的是最后一帧。
