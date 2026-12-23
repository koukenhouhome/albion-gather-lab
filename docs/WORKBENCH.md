# 工作台

工作台是本机上的一个常驻服务：Claude 通过 MCP 工具看游戏、操作游戏，用户通过网页看状态。“眼睛”和急停来自 Issue #7，输入工具来自 Issue #27，状态树、决策记录和对账来自 Issue #44，决策引用的画面存盘和回查来自 Issue #55，实时检测页面来自 Issue #67，录像来自 Issue #68，网页共用的顶栏、安全条和总览页的诊断信息来自 Issue #77，stdio 代理、经同意解除急停和 `/play` 技能来自 Issue #101。设计理由见 ADR 0004、0005、0010、0011 和 0012。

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

- 总览（状态页）：<http://127.0.0.1:18765>（见下面“网页”）
- 实时检测页面：<http://127.0.0.1:18765/live>（见下面“实时检测页面”）
- 在 Claude 桌面应用的浏览器面板里：`.claude/launch.json` 有两项，`workbench` 启动工作台并打开页面，`workbench-running` 只打开已经在运行的工作台。
- 要录像或让 Claude 操作游戏时，在会话里调用 `/play`（`.claude/skills/play/SKILL.md`）：Claude 查工作台、没运行就在浏览器面板启动并打开状态页，再查急停和人类输入，等到可以开始；结束时交还租约并放回急停。
- 同一时间只能运行一个工作台，第二个会报错退出，端口也不能改。整台机器只能有一个输入控制器（ADR 0013）：工作台运行时 `python -m agl_io input-trial` 会被拒绝，反过来也一样，错误里写着占用输入的进程号和程序名。上一个持有者被强行结束过时，工作台启动时会先松开 Windows 认为还按着的键和鼠标键，审计里记一条 `previous_owner_crashed`。
- agent 在工作台进程里作为托管任务运行（`AgentHost`，ADR 0013），和 Claude 共用急停、租约和审计：agent 持有租约时 Claude 的 `acquire_input` 被拒绝（`lease_held_by_other`）；agent 失去租约（急停、人类输入、过期、被收回）就结束，解除急停后不会自己恢复。启动和停止见下面“规则 agent”。
- 要运行规则 agent 时，用 `detect` 依赖组启动：`uv run --group detect python -m agl_workbench`（节点检测模型要 Ultralytics 和 torch，ADR 0009）。不带这个组启动时其他功能照常，只是 agent 不能启动，控制台和状态页会说明原因。
- 游戏窗口出现后自动开始截屏，消失后自动停止。截屏期间游戏四周有黄框，Windows 10 上关不掉（ADR 0010）。

## 急停

- **工作台每次启动都处于急停状态**，按一次物理 `Pause` 键解除；再按一次又会急停。物理 `Pause` 能解除任何急停，程序注入的 `Pause` 键不能。
- 网页安全条上的“紧急停止”按钮（每一页都有）和 MCP 工具 `emergency_stop` 只能触发急停。网页和 MCP 工具都不能解除。
- **经你同意由 Claude 解除**（Issue #101，ADR 0004 第 5 条、ADR 0011 第 5 条）：你在会话里明确说同意（例如“同意解除急停”）之后，Claude 先告诉你要执行的命令，再运行

  ```powershell
  uv run python -m agl_workbench.clear_stop --consent "同意解除急停" --reason "开始 /play"
  ```

  `--consent` 是你的原话，写进审计日志。它只能解除两种急停：**工作台启动时的急停**和 **Claude 调用 `emergency_stop` 造成的急停**。你按的 `Pause`、网页“紧急停止”、程序注入的 `Pause`、按键监视无响应造成的急停只能用物理 `Pause` 解除；Claude 急停之后你又点了“紧急停止”，也变成只能用 `Pause` 解除。另外要求 3 秒内没有人类输入、审计日志能写；和物理 `Pause` 一样不要求游戏在前台（你是在 Claude 的窗口里打的“同意”）。退出码：0 已解除，1 被拒绝（打印原因，例如 `not_clearable`、`human_input`），2 连不上工作台、令牌不对或解除记不进审计日志（这时急停保持不变）。

- 等待命令 `uv run python -m agl_workbench.ready --timeout 180`：每 2 秒查一次，等急停解除、3 秒内没有人类输入（加 `--quiet-only` 时只等松手，不等急停，用在 `clear_stop` 因 `human_input` 被拒之后）。退出码：0 可以开始，1 超时或等不来（按键监视没运行、审计日志写不进去），2 连不上工作台。`/play` 用它代替反复询问。
- 成功和拒绝都写进审计日志：`kind` 是 `emergency_stop`，发起方 `claude`，成功是 `cleared` / `consent`，拒绝是 `denied` 加原因；`detail` 里有急停来源（`cause=system/startup` 等）、同意原文和理由。
- 它走的是单独的 HTTP 请求 `POST /control/clear-stop`：要 `AGL_WORKBENCH_TOKEN`，带 `Origin` 的请求（浏览器）一律拒绝，所以网页上没有、也做不出解除按钮。
- `get_status` 的 `input.stop_cause` 是急停来源，`input.clear_stop_with` 说明现在的急停能怎么解除，`input.last_consent_clear` 是上一次经同意的解除（之后你用 `Pause` 解除过就清空）。

## 网页

所有页面共用一个基础模板（`templates/base.html`）：一份 `<head>`、顶栏导航和全局安全条（Issue #77）。新页面继承它，只写自己的内容；导航项加在 `web.py` 的 `NAV` 里。

**顶栏导航**：总览 `/`、实时检测 `/live`。当前页加粗，带下划线（`aria-current="page"`）。

**安全条**：在导航下面，滚动时固定在顶部，每秒刷新一次（`/status/strip`）。从左到右：

| 项目     | 显示什么                                                                                                                                                                                                                                   |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 急停     | “没有急停”或“已急停（来源），按 Pause 解除”；Claude 经同意可以解除时加“或经你同意由 Claude 解除”；上一次是 Claude 经你同意解除的，写“急停由 Claude 经你同意解除”和同意原文。急停时，或者按键监视没在运行（`Pause` 键无效）时，**整条变红** |
| 租约     | 谁持有、还剩几秒                                                                                                                                                                                                                           |
| 截屏     | 帧率                                                                                                                                                                                                                                       |
| 状态     | 状态树的判断路径，和实时检测页面读的是同一次判断（`peek_state`，同一帧只判断一次，不存快照，不影响 Claude）                                                                                                                                |
| 录像     | 在不在录、录了多少帧                                                                                                                                                                                                                       |
| 焦点     | 最近一次把游戏切到前台的结果（10 分钟内）：用的方法；切不过去或游戏最小化时**标红**，请你点一下或还原窗口                                                                                                                                  |
| 紧急停止 | 最右边的按钮。不要求页面令牌，工作台重启后旧页面上也按得动                                                                                                                                                                                 |

工作台停掉或连不上时，每页顶部出现“连不上工作台”，安全条和其他每秒刷新的区域变暗，显示的是断开之前的状态。

**总览**（`/`）：宽度 1100px 以上分两栏，窄屏一栏。

- 左栏：五盏灯（游戏、窗口、截屏、输入租约、急停），下面是诊断信息和游戏、服务的细节。
- 右栏：录像（见下面“录像”），下面是规则 agent（见下面“规则 agent”）。

诊断信息回答“Claude 为什么停了”，和 `get_status` 返回的是同一个模型（Issue #7 决定 11）：

| 项目         | 显示什么                                                                                                                                                                                                               | `get_status` 里的字段                        |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| 人类输入     | 上次你动键盘或鼠标是几秒前（`Pause` 键也算）                                                                                                                                                                           | `input.since_human_input_s`                  |
| 上次收回租约 | 这次运行里最近一次租约不是被交还、而是被收回的：谁的租约、原因（例如 `engaged` 目标名牌出现、`guard_blind` 守卫看不到画面、`human_input` 你动了键盘或鼠标、`emergency_stop` 急停、`lease_expired` 到期）、时间和帧编号 | `input.last_lease_end`                       |
| 画面存档     | `AGL_DATA_ROOT/frames` 的用量和上限 20 GB（超过上限时，工作台启动时删掉最旧的运行）。用量每分钟在后台量一次，不拖慢页面；工作台刚启动、还没量完时显示“正在测量”                                                        | `storage.frames_bytes`、`frames_limit_bytes` |
| 剩余磁盘     | 数据目录所在磁盘的剩余空间；不到 20 GB（录像开始所需）时标红                                                                                                                                                           | `storage.disk_free_bytes`                    |
| 急停解除     | 上一次是不是 Claude 经你同意解除的：是的话**标红**，写几秒前和同意原文（Issue #101）                                                                                                                                   | `input.last_consent_clear`                   |
| 审计日志     | 能不能写。写不了时标红，并说明原因：这时不能给租约，也不能发送输入，修好日志后要重启工作台（Issue #50）                                                                                                                | `input.audit_problem`（`null` 表示能写）     |

帧编号：守卫收回时是它判断的那一帧，其他情况是收回那一刻的最新一帧。

## 实时检测页面

<http://127.0.0.1:18765/live>（顶栏导航里的“实时检测”）每秒看一次最新的一帧，显示状态树的判断。用法：一边玩游戏一边开着它；看到判错了，记下页面上的帧编号和时间，事后按“运行编号 + 帧编号”回查录像或保存的画面。

页面上有：

- 判断路径，例如 `visible > in_game > gathering`；某一层判不出来时显示 `unknown`。
- 帧编号、这一帧的时间（本机时钟）、运行编号、状态树版本、判断耗时（状态树和缩略图各自的毫秒数）。
- 480×270 的缩略图，和判断用的是同一帧。
- 每一层的表格：这一层每个状态的每个检测要素的数值、阈值、是否成立、置信度。成立的状态带 ✓，树走进去的状态是绿色；标“（参考）”的要素不影响判断。窗口层的要素看的是进程和窗口探测，不是画面，没有阈值，显示“-”。
- 最近 60 秒的变化：判断路径每变一次记一行（时间、帧编号、新路径），最新的在上面。从打开页面时开始记，关掉页面就不再记；没有变化时只有一行，即现在的路径。

页面只读，不影响 Claude：

- 它不固定帧、不存快照，也不把看过的帧算作 Claude 看过的帧。开着它，`get_state` 返回的快照照样能被 `act` 引用（`get_state` 的 8 个快照名额只有 `get_state` 自己会占用）。
- 状态树只在页面请求时运行：同一帧只判断一次，开几个标签页也不会多算；没有页面打开时不运行。
- 在 1920×1080 的真实画面上，一次判断约 25 毫秒，缩略图约 11 毫秒（Issue #67，`state_obs_tune_v1` 里 27 帧的中位数，离线测量）。每秒一次，约占一个 CPU 核心的 4%。
- 页面上没有写操作。“标记误判”按钮另开 Issue，写操作的认证用下面“录像”一节的页面令牌（#68）。

## 录像

专门录研究素材时用（ADR 0005 第 3 条）：每段只录一个目标（一个状态或一个检测要素），存成无损 PNG 序列，元数据从一开始就写好，以后按状态整理数据（#36）。录像只截屏，不发送任何输入。

三个入口共用工作台里的同一个录像组件，同一时间只有一段在录；正在录时再开始一段会被拒绝，并说明正在录的是哪一段、从哪个入口开始的。任何入口都能停止任何入口开始的录像。

| 入口   | 怎么用                                                                                                                                                                                                             |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 网页   | 总览右栏的“录像”：选目标，填会话编号，点“开始录制”。在录时表单收起，只显示进度（目标、帧数、丢帧数、已录时间和最长时间）和“停止录制”；没在录时没有“停止录制”。按钮不是红色（红色只给急停）。安全条上也显示在不在录 |
| MCP    | `start_recording`、`stop_recording`；进度在 `get_status` 的 `recording` 里                                                                                                                                         |
| 命令行 | 见下面；它调用正在运行的工作台的 MCP 工具，工作台没运行时不能录                                                                                                                                                    |

```powershell
uv run python -m agl_workbench.record start --target in_game/gathering --session s15
uv run python -m agl_workbench.record status
uv run python -m agl_workbench.record stop
```

命令行要求 `AGL_WORKBENCH_TOKEN`；退出码 0 成功，1 被工作台拒绝（打印原因），2 连不上工作台或没有令牌。

### 录像中断线重连

用户 2026-12-23 决定（#88）：录像或 Claude 操作游戏时遇到断线，**不停录、不交还给用户**，等游戏自己重连。依据：断线后游戏一般 5–20 秒内自己恢复，还在同一次登录里（`docs/game/client.md`“断线和重连”）。

- 看到 “Connection Problem?” 横幅或 “Reconnecting...”（状态树客户端层判“未知”）时：录像继续，不发输入，每 5 秒用 `get_state` 看一次。
- 回到游戏（判 `in_game`）后：接着做原来的事。断线的帧留在录像里，标注时照常标，正好用来检验判定在“未知”画面上不会误判。
- 等满 60 秒还没恢复，或者掉回登录画面、出现“无法连线”弹窗：停止录像（`stop_recording`），交还租约，告诉用户。登录画面会显示账号邮箱，不要录进去（`docs/game/client.md`）。
- 断线可能发生在两次查看之间而没被看到，所以每次点击后都要确认画面有反应（`act` 返回的变化区域，或下一次 `get_state`），没反应就重新看状态再决定。

### 参数

| 参数                       | 默认     | 说明                                                                                                                                                                                                                                                                                          |
| -------------------------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 目标 `target`              | 必填     | 状态路径，写法和测试集的 `labels.csv` 一样从客户端层往下（`login`、`in_game`、`in_game/gathering` 等）；或检测要素名（`gather_bar_rail` 等）；或 `none`（状态树里没有的画面，例如召唤坐骑，备注必填）。取值来自当前状态树，窗口层的 `no_window`、`minimized` 没有画面，不能选。网页上是下拉框 |
| 会话 `session`             | 必填     | 这次游戏会话的编号，例如 `s15`（小写字母、数字、`-`、`_`）。测试集按会话划分（#46）。网页会预先填好上次用的                                                                                                                                                                                   |
| 备注 `note`                | 空       | 画面上有什么、为什么录；最多 200 字                                                                                                                                                                                                                                                           |
| 来源 `source`              | `manual` | 这批录像属于哪次采集，例如 `i68`                                                                                                                                                                                                                                                              |
| 帧率 `fps`                 | 4        | 1–10。测试集每次访问最多计 5 帧、间隔至少 2 秒，4 帧/秒已经足够，更高只多占磁盘                                                                                                                                                                                                               |
| 最长 `max_minutes`         | 20       | 到时自动停止，最多 120                                                                                                                                                                                                                                                                        |
| 磁盘余量下限 `min_free_gb` | 20       | 剩余空间低于它时拒绝开始；录到一半低于它时自动停止（每 5 秒检查一次）。网页上固定为 20                                                                                                                                                                                                        |

1080p 时每帧约 2.8 MB，4 帧/秒每分钟约 0.7 GB，20 分钟约 13 GB（按 #60 实测的单帧大小估算）。

### 输出

`AGL_DATA_ROOT\recordings\<来源>\<会话>-<序号>\`，序号在同一来源、同一会话里从 01 开始递增，例如 `recordings\manual\s15-01\`：

- `s15-01-00001.png` …：每个录下的帧一张无损 PNG（状态树按颜色判断，有损格式会改变它量到的值）。
- `frames.csv`：每张 PNG 一行，PNG 写完才写这一行，所以只列完整的文件。列：`file`、`frame_id`（工作台这次运行里的帧编号）、`monotonic_ns`、`session_ns`（截屏时刻，和审计日志、决策记录同一个时钟）、`captured_local`（本机时间，到毫秒）。
- `recording.json`：开始时就写（`stop_reason` 为 `null`），停止时重写。内容：目标和它的种类（`state`、`element`、`none`）、备注、来源、会话、段名、帧率、最长时长、磁盘余量下限、从哪个入口开始和停止（`web`、`mcp`、`cli`）、工作台运行编号、代码版本、状态树版本、截屏后端、开始和结束时间（本机时间和单调时钟）、停止原因和说明、写下的帧数 `frames_written`、丢掉的帧数 `frames_dropped`、取帧时没有新帧的次数 `samples_without_new_frame`（游戏卡住或最小化）。格式定义是 `agl_workbench.recorder.RecordingManifest`。

停止原因：

| `stop_reason`      | 什么时候                                            |
| ------------------ | --------------------------------------------------- |
| `requested`        | 有人点了停止或调用了停止（`stopped_via` 写明入口）  |
| `max_duration`     | 到了最长时长                                        |
| `low_disk`         | 剩余空间低于下限                                    |
| `workbench_closed` | 工作台关闭（Ctrl+C）                                |
| `write_failed`     | 写 PNG 或 `frames.csv` 失败；`stop_detail` 写明原因 |

`recording.json` 的 `stop_reason` 一直是 `null` 时，说明工作台没来得及写结尾就退出了（例如被强制结束）；`frames.csv` 里列出的帧仍然完整。

### 不拖慢截屏

录像不另开截屏会话，从工作台已有的截屏取最新帧。取帧线程按帧率取帧，放进一个最多 3 帧的队列；编码线程写 PNG（1080p 约 0.2 秒一帧）。编码跟不上时，取帧线程直接丢掉这一帧并计数（`frames_dropped`），不等编码，截屏循环不受影响（ADR 0005 第 2 条）。

### 网页写操作的认证

开始和停止录像会写磁盘，所以这两个请求比只读页面多两道检查（ADR 0011 第 4 条，2026-12-23 修订）：

- **页面令牌**：工作台每次启动生成一个随机令牌，放进每一页（基础模板的 `<body hx-headers=…>`），HTMX 在写请求里用 `X-AGL-CSRF` 头带回来。别的网站读不到我们的页面，所以拿不到它。工作台重启以后，旧页面的令牌失效，点按钮会显示“页面令牌不对……请刷新页面”。
- **必须带 `Origin` 而且是自己的**：浏览器发的写请求都带 `Origin`。不带的是浏览器以外的程序，它们走 MCP（要 `AGL_WORKBENCH_TOKEN`）。

“紧急停止”按钮仍然不要求令牌：停止总是安全的，页面令牌失效时也必须按得动。

## 规则 agent

v0.2 的规则 agent（Issue #89，ADR 0013）作为工作台的托管任务运行：自己申请输入租约（发起方 `agent`），找画面里的锡矿、走过去采、判采完、找下一个。规则和参数见 `docs/modules/agent.md`“规则 agent”。

- **启动**：总览页右栏的“启动 agent”按钮（要页面令牌和本页的 `Origin`，和录像一样），或 MCP 工具 `start_agent`。启动前先解除急停、手离开键鼠 2 秒以上，Claude 不要持有租约。agent 先加载检测模型（几秒，并按资产清单核对权重），然后申请租约；申请不到（急停、人类输入、目标框还在）就直接结束，状态写“没拿到租约”。
- **停止**：“停止 agent”按钮（不要求页面令牌，和紧急停止按钮一样）、MCP 工具 `stop_agent`、急停、或者你动一下键鼠。都会先收回租约（松开按住的键和鼠标键），再结束任务。
- **自己交还**：看不到可点的活矿（约 3 秒）、连续放弃 3 个目标、目标框出现、面板被打开、掉回登录画面、画面过渡超过 30 秒时，agent 写一条 `hand_back` 后结束。断线重连期间不发输入、只等待（`wait`）；但游戏窗口最小化或截屏超过约 1 秒没有新帧时，守卫照样收回租约（`guard_blind`），agent 交还。输入层连续拒绝 3 次点击（例如游戏在后台、Windows 不让切到前台）时也交还（`input_refused`），这时请点一下游戏窗口再启动。
- **守卫**：agent 持有租约时，工作台的守卫同样每 100 ms 看最新帧，出现目标框就收回租约（`engaged`），看不到画面也收回（`guard_blind`）。agent 申请到租约后立即检查一次。
- **决策记录**：每个决定写一条决策方为 `agent` 的记录，理由以规则名开头（例如 `click_nearest_node: …`、`detour_left: …`、`node_done: …`）；点击先写记录再发输入，写不进去就不发。失去租约时写 `hand_back`，理由 `lost_input: …`。`node_done` 的引用帧和前后片段在后台保存，agent 不停下等 5 秒（#89 决定 4）；存不下时状态页标红“证据没存下”，记录保留。
- **状态**：总览页和 `get_status` 的 `agent`：是否能启动、运行中还是怎样结束的（`finished`、`stopped`、`lost_input`、`denied`、`crashed`）和原因、状态机所处的阶段（找矿、走向矿、绕行、采集中、等画面稳定）、这次采完几个。

## MCP 工具

| 工具              | 作用                                                                                                                                                 |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `get_status`      | 游戏窗口、截屏、输入安全（含上次收回租约、审计日志能不能写）、录像、存储和服务的状态                                                                 |
| `get_state`       | 用状态树判定“现在在哪”，返回状态快照，并固定判定用的那一帧。`include_image` 为 true 时同时返回这一帧的 JPEG                                          |
| `screenshot`      | 最新一帧，原分辨率。`region` 指定区域（客户区像素），返回 PNG；不指定时返回整个画面的 JPEG。`save_as` 另存一份无损 PNG，返回里的 `saved_path` 是路径 |
| `emergency_stop`  | 触发急停，理由写进审计日志                                                                                                                           |
| `acquire_input`   | 为 Claude 申请输入租约（默认 30 秒，每次输入自动续期，最长 300 秒）                                                                                  |
| `release_input`   | 交还租约，并松开所有按住的键和鼠标键                                                                                                                 |
| `focus_game`      | 把游戏窗口切到前台（要持有租约，不发送输入，见“切到前台”）。`act`、`act_sequence` 遇到游戏在后台时会自己切，一般不用单独调用                         |
| `act`             | 一个基本动作：移动、左右中键点击、按下和松开、按住指定时长、拖拽、滚轮、点按、按下和松开键、按住键、组合键                                           |
| `act_sequence`    | 定时序列：每步带开始时间（毫秒，最多 30000），在本机按时执行；每步消耗一个频率令牌，默认最多 20 个，所以一次最多 20 步                               |
| `record_decision` | 记录不发输入的决定：`wait`（等待）、`node_done`（节点采完）、`hand_back`（交还给用户）、`give_up`（放弃这个目标）                                    |
| `start_recording` | 开始录像（见“录像”），同一时间只有一段                                                                                                               |
| `stop_recording`  | 停止录像，等最后几帧写完再返回                                                                                                                       |
| `start_agent`     | 启动规则 agent（见“规则 agent”）。agent 自己申请租约；Claude 持有租约时先 `release_input`                                                            |
| `stop_agent`      | 停止规则 agent：收回它的租约（松开按住的键）并结束任务；没在运行时什么也不做                                                                         |

- 截图存在 `AGL_DATA_ROOT\screenshots\`，文件名是“时间-帧编号-名字.png”。
- 帧编号和快照编号只在工作台的一次运行里唯一，重启后重新计数。每次运行有一个运行编号（例如 `20261218-153012-a3f9`），写在快照和决策记录里；回查画面时按“运行编号 + 帧编号”定位（见下面“保存的画面”）。
- 前九个工具在 `.claude/settings.json` 里逐个放行（ADR 0004 第 6 条）。新增工具时不会自动放行：`start_recording`、`stop_recording` 没有放行，Claude 每次调用都要你批准（录像会占用大量磁盘）；`focus_game`（Issue #39）也还没有放行；`start_agent`、`stop_agent`（Issue #89）没有放行，Claude 每次启动或停止 agent 都要你批准。

### 状态快照（`get_state`）

状态树放在 `agl_agent.state`（ADR 0012 第 1、9 条）。工作台用自己的最新帧跑状态树，返回的快照包括：

- `snapshot_id`、`run_id`、`ts`、`tree_version`（状态树定义的版本号，定义改变时加一）。快照编号是字符串 `<run_id>/<n>`（例如 `20261218-153012-a3f9/3`），所以工作台重启以后，上一次运行的快照编号不会指到新运行里的快照。
- `frame`：判定用的帧（`frame_id`）。这一帧被固定下来，和 `screenshot` 共用 8 帧的名额。窗口层判成 `no_window`（没有客户端窗口，可能在启动器，也可能什么都没开）或 `minimized` 时没有画面，`frame` 为空，快照只有探测结果。
- `path`：从窗口层往下每层的结果。`state` 是这一层判定的状态，`confidence` 是它的置信度；`matched` 是这一层成立的状态，一个都没有或不止一个时 `state` 为空，表示这一层“未知”，树停在这里。层次和状态：窗口层 `window`（`no_window`、`minimized`、`visible`），客户端层 `client`（`login`、`character_select`、`loading`、`in_game`），游戏内层 `game`（`operable`、`gathering`、`channeling`、`occluded`、`engaged`）；含义和检测要素见 ADR 0012 第 1 条和 `agl_agent.state.screen`（Issue #45；`channeling` 见 #69）。
- `elements`：每个检测要素的值、置信度、是否达到门槛、来源（检测器、版本、帧）。
- `observations`：画面里可以同时有多个的东西（例如锡矿节点），第一版为空。

工作台保留最近 8 个快照，`act`、`act_sequence` 和 `record_decision` 只能引用这 8 个。快照的帧和 `screenshot` 共用 8 帧的固定名额（ADR 0012 第 5 条）：`get_state` 之后连续截了 8 张以上的图，快照的帧会被挤出去，这时 `act` 会被以 `frame_unknown` 拒绝，重新 `get_state` 即可。

### 输入工具怎么用

1. 用户：启动工作台，按一次 `Pause` 解除急停（或者在会话里同意由 Claude 解除，见“急停”），然后手离开鼠标和键盘。`/play` 技能把这一步和下面的检查串起来做。游戏窗口不用先点到前台：`act` 会自己切（见“切到前台”）；Windows 不让切时会响一声，那时再点一下。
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
   - `focus`：执行前游戏在后台、工作台先切了一次前台时，切换的结果（见“切到前台”）；游戏本来就在前台或没有租约时为 `null`。
6. 用完 `release_input`。

- 这些工具的所有输入都经过输入库的 `InputController`，安全检查（急停、租约、前台、客户区、频率上限、依据帧）都在那里执行；工具层不发送输入。Claude 操作游戏优先用这些工具；computer use 只是短时、用户在场时的例外，不经过这些安全检查（ADR 0004 第 8 条）。每次调用都写进审计日志（`AGL_DATA_ROOT\audit\input-YYYYMMDD.jsonl`），发起方是 `claude`，依据的帧在 `intent.based_on` 里。
- `act_sequence` 只在第一步之前，用快照的帧检查一次每个点击位置的画面；后面的步骤不再比较画面（急停、租约、人类输入、前台、客户区每步都检查）。前面的步骤可能改变后面点击的位置时，分成几次 `act`，中间重新 `get_state`。
- 同一时间只执行一个输入调用：第二个调用等第一个观察完再开始，变化区域不会混在一起。
- 审计日志里的 `before` 是输入库开始执行时的最新帧，可能比返回值里的 `before_frame` 晚一两帧。
- 用户动了鼠标或键盘、或者急停被触发时，租约会被收回。这时 Claude 应该停下来问用户，不要自己马上再申请。
- **有目标时自动交还**（Issue #56，ADR 0012 第 3 条）：Claude 持有租约期间，工作台的后台线程每 100 ms 看一次最新帧（有新帧才跑状态树，只看最新的一帧）。游戏内层判成“有目标”（`engaged`，头像右侧出现目标框：被攻击，或者只是选中了目标）时，立即收回 Claude 的租约：松开所有按住的键和鼠标键，正在执行的 `act_sequence` 在下一步之前中止（返回 `aborted`、`engaged`），审计日志写一条 `lease / revoked`，原因 `engaged`，`detail` 写帧号；这一帧存成 PNG，放在“保存的画面”一节的运行目录里（另开线程保存，不拖慢下一轮检查；存不下时在工作台终端打印 `warning: the frame … was not saved`）。之后拿旧租约的调用返回 `rejected`、`engaged`，`hint` 要求 Claude 不再申请租约，用 `record_decision` 记一条 `hand_back`，交还给用户。目标框还在时，`acquire_input` 在返回之前就判定一次，直接以 `engaged` 拒绝。不会急停，用户直接接手即可。
  - 失败即关闭：检查本身出错时以 `guard_error` 收回，持有租约时超过 1 秒没有新帧时以 `guard_blind` 收回；线程继续运行。没有租约时不检查，用户自己操作不受影响。
  - “只选中目标”也会触发（单帧分不开，v0.1 不打怪，按保守处理接受）。这些调用都有决策记录和审计行，对账照常一一对上。

### 切到前台

Issue #39（方案 A）：游戏不在前台时，输入库拒绝发送（`game_not_foreground`）。以前要你点一下游戏窗口，现在工作台自己切。

- **自动**：每次 `act`、`act_sequence` 执行之前，游戏不在前台、Claude 又持有租约时，工作台先切一次前台，再照常执行；输入库的前台检查仍然由它自己做。切不过去时不再重试，动作以 `game_not_foreground` 被拒绝，`hint` 请 Claude 叫你点一下。
- **手动**：`focus_game` 做同一件事，返回 `outcome`、`method`、`tried`、`detail` 和输入状态。
- **怎么切**：先调用 `SetForegroundWindow`，0.5 秒内游戏没到前台时，用 `AttachThreadInput` 再试一次（把工作台线程的输入挂到当前前台窗口的线程上，再 `SetForegroundWindow`、`BringWindowToTop`，然后解除）。成败只看之后游戏是不是前台窗口，不看函数的返回值。游戏最小化时不还原，返回 `game_minimized`。
- **为什么安全**：切前台不发送任何键盘或鼠标事件，但会改变你的按键去哪里，所以和输入一样要持有租约、写审计日志：申请租约要求 2 秒内没有人类输入，持有期间你一动键盘或鼠标，租约就被收回，切换途中也会停下（`aborted`）。所以你打字时不会被抢走焦点。不用驱动级或硬件模拟的输入（ADR 0001）。
- **提示**：Windows 不让切（`focus_failed`）或游戏最小化（`game_minimized`）时，工作台用系统提示音响一声，安全条的“焦点”一项标红。
- **审计**：每次切换写一条 `kind` 为 `focus` 的审计记录（`schema_version` 6）：`outcome` 为 `executed`（`detail` 以 `method=set_foreground_window` 或 `method=attach_thread_input` 开头，或者是 `already in the foreground`）、`failed`（`focus_failed`，Windows 没让切）、`rejected`（没试，例如 `no_lease`）或 `aborted`。`detail` 写着每种方法 Windows 返回了什么、游戏有没有到前台。数 `method=set_foreground_window` 和 `method=attach_thread_input` 的条数，就知道单用 `SetForegroundWindow` 成功了多少次（Issue #39 标准 7）。
- 自动切换在动作之前做，不重试同一个意图，所以每个意图仍然只有一条动作记录，对账不受影响。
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

- 按 `intent_id` 把审计日志里的输入请求（类型 `action`）和决策记录一一对上，列出只在审计日志里有的、只在决策记录里有的，以及出现不止一次的 `intent_id`。不发输入的决定只计数，不参与匹配。
- 默认同时对 Claude 和规则 agent 的输入（Issue #89）：发起方和决策方要一致，`claude` 发起的输入由 `claude` 的记录对上，`agent` 发起的由 `agent` 的记录对上，不一致的单独列出。`--issuer claude` 或 `--issuer agent` 只对一方。
- `--to` 省略时只看 `--from` 那一天；数据目录默认取 `AGL_DATA_ROOT`，也可以用 `--data-root` 指定。
- 退出码：0 两边一致，1 有对不上的条目，2 数据目录不存在、文件读不了或参数错误。
- 两份日志都按本地日期分文件。午夜前后的一次调用可能把决策记录写在前一天、审计记录写在后一天，范围的边界落在那里时把相邻的一天也包括进来。
- 能读 `schema_version` 为 3、4、5 的旧审计日志（Issue #44 决定第 4 条；5 只加了节点观测记录，Issue #87；6 只加了 `focus` 类记录，Issue #39）。

### 连接

`.mcp.json` 把工作台注册成 stdio 服务器 `agl_workbench.mcp_proxy`（Issue #101，ADR 0011 第 2 条）：每个 Claude 会话开始时，Claude Code 自己用 `uv run` 启动这个代理，它总能连上，所以**工作台可以在会话开始之后再启动**，不用打开 `/mcp` 重新连接。

- 代理用所在工作树的代码列出工具，每次调用带 `AGL_WORKBENCH_TOKEN` 转发到 `http://127.0.0.1:18765/mcp`，原样返回工作台的结果。
- 工作台没运行时，调用返回工具错误“The workbench is not running …”，启动工作台以后下一次调用就通。
- 一次调用最多等 180 秒（比最长的 `act_sequence` 还长）；超时返回“The workbench gave no answer …, the call may still be running”，这时先 `get_status`，不要盲目重发输入。
- 令牌没设置时，调用返回 `AGL_WORKBENCH_TOKEN is not set …`；令牌不对时返回工作台的 401。
- 工具列表来自会话所在工作树的代码；正在运行的工作台可能是别的工作树启动的，两边工具不一致时以工作台的回答为准（例如“Unknown tool”）。
- 第一次在某个目录里使用时，Claude Code 可能会先请你批准这个 MCP 服务。

为什么不用 HTTP 直连：Claude Code 在会话开始时连接 MCP 服务器，早于 SessionStart 钩子（Issue #101 实测：Claude Code 2.1.319，连接请求比钩子早 0.2 秒），会话开始时工作台没运行，HTTP 服务器就一直是 `failed`，只能在 `/mcp` 里重连或开新会话。`agl_workbench.record` 和测试仍然直接用 HTTP 端点；连接之后工作台重启也不用重新连接（无会话模式）。

## 代码里的位置

- 包 `packages/workbench`，导入名 `agl_workbench`，依赖 `agent`、`io`、`contracts`，从 `agent` 只导入公开接口：`agl_agent.state`、规则 agent `agl_agent.policy` 和节点检测器，不导入评测工具（import-linter 检查，ADR 0002、ADR 0012 第 9 条）。
- 规则 agent 的托管任务 `agl_workbench.agent_task`，加载检测模型 `agl_workbench.detector`（Issue #89）。
- 网页和 MCP 工具共用一个进程；录像组件 `agl_workbench.recorder`，画面存盘 `agl_workbench.evidence`。
- stdio 代理 `agl_workbench.mcp_proxy`，经同意解除急停的命令 `agl_workbench.clear_stop`（Issue #101）。
- 测试用的假对象在 `agl_workbench.testing`。

## 常见问题

- **`AGL_WORKBENCH_TOKEN is not set`**：按上面设置令牌，再重启终端或 Claude 桌面应用。
- **`cannot listen on 127.0.0.1:18765`**：已经有一个工作台在运行，或者端口被 Windows 保留（错误码 10013）。用 `netsh interface ipv4 show excludedportrange tcp` 查看保留的端口段。
- **截图的 `age_ms` 很大**：游戏最小化或者卡住了，返回的是最后一帧。
