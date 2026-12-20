# 工作台

工作台是本机上的一个常驻服务：Claude 通过 MCP 工具看游戏、操作游戏，用户通过网页看状态。“眼睛”和急停来自 Issue #7，输入工具来自 Issue #27，状态树、决策记录和对账来自 Issue #44，决策引用的画面存盘和回查来自 Issue #55。设计理由见 ADR 0004、0005、0010、0011 和 0012。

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

| 工具              | 作用                                                                                                                                                 |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `get_status`      | 游戏窗口、截屏、输入安全和服务的状态                                                                                                                 |
| `get_state`       | 用状态树判定“现在在哪”，返回状态快照，并固定判定用的那一帧。`include_image` 为 true 时同时返回这一帧的 JPEG                                          |
| `screenshot`      | 最新一帧，原分辨率。`region` 指定区域（客户区像素），返回 PNG；不指定时返回整个画面的 JPEG。`save_as` 另存一份无损 PNG，返回里的 `saved_path` 是路径 |
| `emergency_stop`  | 触发急停，理由写进审计日志                                                                                                                           |
| `acquire_input`   | 为 Claude 申请输入租约（默认 30 秒，每次输入自动续期，最长 300 秒）                                                                                  |
| `release_input`   | 交还租约，并松开所有按住的键和鼠标键                                                                                                                 |
| `act`             | 一个基本动作：移动、左右中键点击、按下和松开、按住指定时长、拖拽、滚轮、点按、按下和松开键、按住键、组合键                                           |
| `act_sequence`    | 定时序列：每步带开始时间（毫秒，最多 30000），在本机按时执行；每步消耗一个频率令牌，默认最多 20 个，所以一次最多 20 步                               |
| `record_decision` | 记录不发输入的决定：`wait`（等待）、`node_done`（节点采完）、`hand_back`（交还给用户）、`give_up`（放弃这个目标）                                    |

- 截图存在 `AGL_DATA_ROOT\screenshots\`，文件名是“时间-帧编号-名字.png”。
- 帧编号和快照编号只在工作台的一次运行里唯一，重启后重新计数。每次运行有一个运行编号（例如 `20261218-153012-a3f9`），写在快照和决策记录里；回查画面时按“运行编号 + 帧编号”定位（见下面“保存的画面”）。
- 九个工具在 `.claude/settings.json` 里逐个放行（ADR 0004 第 6 条）。新增工具时不会自动放行。

### 状态快照（`get_state`）

状态树放在 `agl_agent.state`（ADR 0012 第 1、9 条）。工作台用自己的最新帧跑状态树，返回的快照包括：

- `snapshot_id`、`run_id`、`ts`、`tree_version`（状态树定义的版本号，定义改变时加一）。快照编号是字符串 `<run_id>/<n>`（例如 `20261218-153012-a3f9/3`），所以工作台重启以后，上一次运行的快照编号不会指到新运行里的快照。
- `frame`：判定用的帧（`frame_id`）。这一帧被固定下来，和 `screenshot` 共用 8 帧的名额。窗口层判成 `no_window`（没有客户端窗口，可能在启动器，也可能什么都没开）或 `minimized` 时没有画面，`frame` 为空，快照只有探测结果。
- `path`：从窗口层往下每层的结果。`state` 是这一层判定的状态，`confidence` 是它的置信度；`matched` 是这一层成立的状态，一个都没有或不止一个时 `state` 为空，表示这一层“未知”，树停在这里。层次和状态：窗口层 `window`（`no_window`、`minimized`、`visible`），客户端层 `client`（`login`、`character_select`、`loading`、`in_game`），游戏内层 `game`（`operable`、`gathering`、`occluded`、`engaged`）；含义和检测要素见 ADR 0012 第 1 条和 `agl_agent.state.screen`（Issue #45）。
- `elements`：每个检测要素的值、置信度、是否达到门槛、来源（检测器、版本、帧）。
- `observations`：画面里可以同时有多个的东西（例如锡矿节点），第一版为空。

工作台保留最近 8 个快照，`act`、`act_sequence` 和 `record_decision` 只能引用这 8 个。快照的帧和 `screenshot` 共用 8 帧的固定名额（ADR 0012 第 5 条）：`get_state` 之后连续截了 8 张以上的图，快照的帧会被挤出去，这时 `act` 会被以 `frame_unknown` 拒绝，重新 `get_state` 即可。

### 输入工具怎么用

1. 用户：启动工作台，按一次 `Pause` 解除急停，点一下游戏窗口让它到前台，然后手离开鼠标和键盘。
2. Claude：`get_state`，记下返回的 `snapshot_id`。快照的帧被固定下来（最多 8 帧），输入工具拿它比较画面；游戏窗口换了（例如重启游戏），固定的帧全部作废。要看画面时加 `include_image: true`（和快照是同一帧），或者另用 `screenshot` 看某个区域的细节。
3. Claude：`acquire_input`。急停没有解除、2 秒内有人类输入、别人持有租约时会被拒绝，错误信息写明原因。
4. Claude：`act` 或 `act_sequence`，必填 `snapshot_id`（第 2 步的快照）、`decision`（简短标签，最多 80 字，例如“点击锡矿节点”）和 `reason`（一到三句理由）；可选 `expect`（预期会看到什么）。依据帧就是快照的帧，**没有 `based_on_frame` 参数了**（Issue #44 改动，旧的调用方式会被当成参数错误）。坐标是客户区像素：整张截图的像素就是客户区像素；只截了一个区域（`region`）时，要在图片里的坐标上加上 `region.x`、`region.y`。键可以写名字（`w`、`space`、`f1`、`shift`、`up` 等，见 `agl_workbench/keys.py`），也可以写扫描码（`scan_code`，方向键等加 `extended`）。

   例子：

   ```json
   {
     "action": { "action_type": "mouse_click", "at": { "x": 960, "y": 540 } },
     "snapshot_id": "20261218-153012-a3f9/3",
     "decision": "点击锡矿节点",
     "reason": "画面中央有一个锡矿节点，周围没有其他玩家。",
     "expect": "1.5 秒内出现采集条",
     "observe_after_ms": 1500
   }
   ```

5. 返回值：
   - `outcome`：`executed`（已执行）、`rejected`（被拒绝，什么都没发送）或 `aborted`（中途停止，按住的都已松开）。
   - `reason`、`detail`、`hint`：拒绝或中止的原因、说明和建议，`reason` 和审计日志里的词相同。
   - `intent_id`、`decision_id`、`snapshot_id`、`based_on_frame`：这次请求在审计日志和决策记录里的编号、所依据的快照和帧。
   - `before_frame`、`after_frame`：调用到达时的最新帧，和等待 `observe_after_ms`（默认 300，最大 5000）之后的最新帧。
   - `change`：两帧之间画面变化的位置。灰度差按 16×16 像素分块，超过阈值的块合并成区域，返回面积最大的 8 个矩形（客户区像素）和变化块的占比。
   - `frames_saved`、`frames_note`：快照的帧有没有存到磁盘（见“保存的画面”）。为 false 时输入照样执行了，`frames_note` 写明原因，要告诉用户。
6. 用完 `release_input`。

- 这些工具的所有输入都经过输入库的 `InputController`，安全检查（急停、租约、前台、客户区、频率上限、依据帧）都在那里执行；工具层不发送输入。Claude 操作游戏优先用这些工具；computer use 只是短时、用户在场时的例外，不经过这些安全检查（ADR 0004 第 8 条）。每次调用都写进审计日志（`AGL_DATA_ROOT\audit\input-YYYYMMDD.jsonl`），发起方是 `claude`，依据的帧在 `intent.based_on` 里。
- `act_sequence` 只在第一步之前，用快照的帧检查一次每个点击位置的画面；后面的步骤不再比较画面（急停、租约、人类输入、前台、客户区每步都检查）。前面的步骤可能改变后面点击的位置时，分成几次 `act`，中间重新 `get_state`。
- 同一时间只执行一个输入调用：第二个调用等第一个观察完再开始，变化区域不会混在一起。
- 审计日志里的 `before` 是输入库开始执行时的最新帧，可能比返回值里的 `before_frame` 晚一两帧。
- 用户动了鼠标或键盘、或者急停被触发时，租约会被收回。这时 Claude 应该停下来问用户，不要自己马上再申请。
- **有目标时自动交还**（Issue #56，ADR 0012 第 3 条）：Claude 持有租约期间，工作台的后台线程每 100 ms 看一次最新帧（有新帧才跑状态树，只看最新的一帧）。游戏内层判成“有目标”（`engaged`，头像右侧出现目标框：被攻击，或者只是选中了目标）时，立即收回 Claude 的租约：松开所有按住的键和鼠标键，正在执行的 `act_sequence` 在下一步之前中止（返回 `aborted`、`engaged`），审计日志写一条 `lease / revoked`，原因 `engaged`，`detail` 写帧号；这一帧存成 PNG，放在“保存的画面”一节的运行目录里（另开线程保存，不拖慢下一轮检查；存不下时在工作台终端打印 `warning: the frame … was not saved`）。之后拿旧租约的调用返回 `rejected`、`engaged`，`hint` 要求 Claude 不再申请租约，用 `record_decision` 记一条 `hand_back`，交还给用户。目标框还在时，`acquire_input` 在返回之前就判定一次，直接以 `engaged` 拒绝。不会急停，用户直接接手即可。
  - 失败即关闭：检查本身出错时以 `guard_error` 收回，持有租约时超过 1 秒没有新帧时以 `guard_blind` 收回；线程继续运行。没有租约时不检查，用户自己操作不受影响。
  - “只选中目标”也会触发（单帧分不开，v0.1 不打怪，按保守处理接受）。这些调用都有决策记录和审计行，对账照常一一对上。
- 让游戏窗口自动获得焦点不在这里做（#27 决定第 4 条），由用户点一下。
- 审计日志写不进去时什么都不发送（ADR 0004 第 5 条，Issue #50）：`acquire_input` 以 `audit_unavailable` 拒绝，`act`、`act_sequence` 返回 `rejected`、`audit_unavailable`，`detail` 里是原因和修法。这种拒绝没有审计记录，但决策记录已经写了，所以对账会把它列为“只在决策记录里有”。原因有三种：审计文件最后一行不完整（上次写到一半磁盘满了）、文件不能写（例如只读）、这次运行中已经有一条记录写失败。前两种在工作台启动时写急停记录就会失败，工作台起不来；第三种之后工作台照常运行（急停、收回租约照样生效），但不再发租约和输入。修法：先腾出磁盘空间或去掉只读；最后一行不完整时，把 `input-YYYYMMDD.jsonl` 最后一个换行之后的残留文字剪切到别的文件里留作检查；然后重启工作台。Claude 遇到这种拒绝要告诉用户，不要自己改审计文件。

### 决策记录

每次 `act`、`act_sequence` 调用，工作台在把请求交给输入库**之前**，用同一个 `intent_id` 往 `AGL_DATA_ROOT\decisions\decisions-YYYYMMDD.jsonl` 追加一条决策记录（ADR 0012 第 6 条）。记录里有快照的完整副本、决策、理由和预期，执行结果不重复写（在审计日志里，按 `intent_id` 对上）。

- 被输入库拒绝的调用也有记录，因为记录先写。
- 下面这些情况作为参数错误，返回工具错误，什么都不发送，审计日志和决策记录都没有这次调用：快照编号不存在或已经过期；快照没有帧（`no_window`、`minimized`）；`decision` 或 `reason` 为空或太长；**决策记录写不进去**（例如磁盘满）。最后一种要告诉用户。
- 不发输入的决定用 `record_decision` 记录，也要带 `snapshot_id`、`decision` 和 `reason`，没有 `intent_id`。`node_done` 必须用 `frames` 写明依据的帧编号（例如节点消失前后的两帧），以便回查画面；这次运行还没截到的帧编号会被拒绝。引用的帧要是 Claude 看过的帧（`get_state` 或 `screenshot` 返回的）：`node_done` 引用已经不在内存里的帧会被拒绝，提示先 `get_state` 再引用它的帧。返回值里的 `frames_saved`、`frames_note`、`clip_dir`、`clip_frames_before`、`clip_frames_after` 见“保存的画面”。
- 输入租约在写记录之前取定：写记录期间租约被收回或换成新的，这次输入按 `no_lease` 拒绝，不会借用新租约。
- 决策记录文件的最后一行不完整时（例如上次写到一半磁盘满了），工作台拒绝再写，输入也随之被拒绝，要先手工修好文件。

### 保存的画面

决策记录只写“运行编号 + 帧编号”，图像另存在 `AGL_DATA_ROOT\frames\`，工作台重启后仍在，用来检查 v0.1 完成条件 1（ADR 0001 第 2 条；Issue #55）：

| 什么                                                            | 什么时候写                                           | 存在哪里                                           |
| --------------------------------------------------------------- | ---------------------------------------------------- | -------------------------------------------------- |
| 决策引用的帧：快照的帧、`record_decision` 的 `frames`，无损 PNG | `act`、`act_sequence` 执行之后；`record_decision` 时 | `frames\<运行编号>\f<帧编号>.png`                  |
| `node_done` 前 20 秒、后 5 秒的片段，每秒 2 帧，JPEG（质量 90） | `node_done` 时，等 5 秒收集“之后”的画面再写          | `frames\<运行编号>\clips\<决策编号>\f<帧编号>.jpg` |
| 片段的索引：每帧的文件名、帧编号、相对决策的时间（`offset_ms`） | 片段最后写，有它说明片段完整                         | `frames\<运行编号>\clips\<决策编号>\clip.json`     |

- `node_done` 返回片段目录 `clip_dir` 和决策之前、之后的片段帧数（`clip_frames_before`、`clip_frames_after`）。某一边是 0（截屏停了，或者取帧失败）时照样记录，`frames_note` 写明片段不全，要告诉用户：这时只有引用的 PNG 能证明节点消失。
- 同一帧只写一次。最近的画面放在内存里一个固定大小的环形缓冲区里（每秒 2 帧、最多 50 张 JPEG，约 20 MB），不会无限增长。
- **写盘失败**（磁盘满、目录只读）：`act`、`act_sequence` 照常执行，返回 `frames_saved: false` 和原因；`wait`、`hand_back`、`give_up` 照常记录，同样返回原因。`node_done` 的帧或片段存不下时拒绝，不写这条记录：它存在的意义就是留证据。缺图像不会让输入变得不安全，缺决策记录才会，所以两者的处理不同（Issue #55 决定第 3 条）。
- **容量上限 20 GB**：工作台启动时，`frames` 超过 20 GB 就按整次运行从最旧的开始删，直到降到上限以下，删了哪些会打印在终端里。当前这次运行、目录里有 `KEEP` 文件的运行，以及名字不像运行编号的目录（例如自己放进去的资料）都不删，后者照样算进总量。要保留的运行（例如验收演示那次），在它的目录里放一个空的 `KEEP` 文件：

  ```powershell
  New-Item -ItemType File "$env:AGL_DATA_ROOT\frames\20261220-140000-a3f9\KEEP"
  ```

  只剩带 `KEEP` 的运行还超过上限时，启动时打印警告，由用户移走或删掉。

回查每次“节点采完”的画面：

```powershell
uv run python -m agl_workbench.review --from 2026-12-20 --to 2026-12-21
```

- 列出每条 `node_done` 决策的运行编号、快照的帧、引用的帧和片段目录，每项后面写 `ok` 或 `MISSING`，片段还写帧数和时间范围（例如 `50 frames, -20.0 s .. +4.5 s`）。片段要 `clip.json` 在、至少有一帧、列出的每张 JPEG 都在才算 `ok`。加 `--all` 列出所有决策。
- 退出码：0 全部都在，1 有缺失，2 数据目录不存在、文件读不了（包括 `clip.json` 格式不对）或参数错误。`--to`、`--data-root` 和对账命令相同。

### 对账

检查每个输入请求都恰好有一条决策记录（v0.1 完成条件 2）：

```powershell
uv run python -m agl_workbench.reconcile --from 2026-12-18 --to 2026-12-19
```

- 按 `intent_id` 把审计日志里发起方为 `claude` 的输入请求（类型 `action`）和决策记录一一对上，列出只在审计日志里有的、只在决策记录里有的，以及出现不止一次的 `intent_id`。不发输入的决定只计数，不参与匹配。
- `--to` 省略时只看 `--from` 那一天；数据目录默认取 `AGL_DATA_ROOT`，也可以用 `--data-root` 指定。
- 退出码：0 两边一致，1 有对不上的条目，2 数据目录不存在、文件读不了或参数错误。
- 两份日志都按本地日期分文件。午夜前后的一次调用可能把决策记录写在前一天、审计记录写在后一天，范围的边界落在那里时把相邻的一天也包括进来。
- 能读 `schema_version` 为 3 的旧审计日志（Issue #44 决定第 4 条）。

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
