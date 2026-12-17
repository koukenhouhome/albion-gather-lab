# 工作台

工作台是本机上的一个常驻服务：Claude 通过 MCP 工具看游戏、操作游戏，用户通过网页看状态。“眼睛”和急停来自 Issue #7，输入工具来自 Issue #27。设计理由见 ADR 0004、0005、0010 和 0011。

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
- 同一时间只能运行一个工作台，第二个会报错退出，端口也不能改：两个工作台各有一份急停状态，按一次 `Pause` 会让一个急停、另一个解除。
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
| `acquire_input`  | 为 Claude 申请输入租约（默认 30 秒，每次输入自动续期，最长 300 秒）                                                                                  |
| `release_input`  | 交还租约，并松开所有按住的键和鼠标键                                                                                                                 |
| `act`            | 一个基本动作：移动、左右中键点击、按下和松开、按住指定时长、拖拽、滚轮、点按、按下和松开键、按住键、组合键                                           |
| `act_sequence`   | 定时序列：最多 100 步，每步带开始时间（毫秒，最多 30000），在本机按时执行                                                                            |

- 截图存在 `AGL_DATA_ROOT\screenshots\`，文件名是“时间-帧编号-名字.png”。
- 帧编号只在工作台的一次运行里唯一，重启后重新计数。
- 七个工具在 `.claude/settings.json` 里逐个放行（ADR 0004 第 6 条）。新增工具时不会自动放行。

### 输入工具怎么用

1. 用户：启动工作台，按一次 `Pause` 解除急停，点一下游戏窗口让它到前台，然后手离开鼠标和键盘。
2. Claude：`screenshot` 看画面，记下返回的 `frame_id`。截图会把这一帧固定下来（最多 8 帧），输入工具才能拿它比较。
3. Claude：`acquire_input`。急停没有解除、2 秒内有人类输入、别人持有租约时会被拒绝，错误信息写明原因。
4. Claude：`act` 或 `act_sequence`，`based_on_frame` 填第 2 步的 `frame_id`。坐标是客户区像素，和截图里的像素相同。键可以写名字（`w`、`space`、`f1`、`shift`、`up` 等，见 `agl_workbench/keys.py`），也可以写扫描码（`scan_code`，方向键等加 `extended`）。
5. 返回值：
   - `outcome`：`executed`（已执行）、`rejected`（被拒绝，什么都没发送）或 `aborted`（中途停止，按住的都已松开）。
   - `reason`、`detail`、`hint`：拒绝或中止的原因、说明和建议，`reason` 和审计日志里的词相同。
   - `before_frame`、`after_frame`：调用到达时的最新帧，和等待 `observe_after_ms`（默认 300，最大 5000）之后的最新帧。
   - `change`：两帧之间画面变化的位置。灰度差按 16×16 像素分块，超过阈值的块合并成区域，返回面积最大的 8 个矩形（客户区像素）和变化块的占比。
6. 用完 `release_input`。

- 这些工具的所有输入都经过输入库的 `InputController`，安全检查（急停、租约、前台、客户区、频率上限、依据帧）都在那里执行；工具层不发送输入。Claude 操作游戏优先用这些工具；computer use 只是短时、用户在场时的例外，不经过这些安全检查（ADR 0004 第 8 条）。每次调用都写进审计日志（`AGL_DATA_ROOT\audit\input-YYYYMMDD.jsonl`），发起方是 `claude`，依据的帧在 `intent.based_on` 里。
- 审计日志里的 `before` 是输入库开始执行时的最新帧，可能比返回值里的 `before_frame` 晚一两帧。
- 用户动了鼠标或键盘、或者急停被触发时，租约会被收回。这时 Claude 应该停下来问用户，不要自己马上再申请。
- 让游戏窗口自动获得焦点不在这里做（#27 决定第 4 条），由用户点一下。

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
