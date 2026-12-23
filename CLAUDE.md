# albion-gather-lab：给 Claude Code 的项目说明

只通过屏幕画面感知的 Albion Online 采集 agent，个人学习研究项目。Claude 是开发伙伴：用工作台提供的手和眼（截屏、输入、录像）帮助开发和调试 agent；开发期还会读画面状态树、替 agent 做决策，agent 最终运行时不依赖 Claude（ADR 0001、0004、0012）。

项目和架构决定以 `docs/adr/` 为准（索引和“尚未决定”清单见 `docs/adr/README.md`）。做相关改动前先读对应的 ADR。重建初期（`v0.2` 里程碑关闭之前）决定变了就直接改原来的 ADR，并在状态行下加一行“修订”（`docs/adr/README.md`）。

## 现状

里程碑：v0.1（Claude 在环采集）已完成（#41）；v0.2（规则 agent 作为工作台托管任务自主采集）进行中，到 2027-01-20，目标和五条完成条件见 ADR 0001 第 2 条，必需的 Issue 是 #29、#66、#87、#88、#89、#90、#91（#86）。

建仓阶段：已有 ADR、从 Wakarito 移植的流程工具（ADR 0003，#2）和 uv workspace 骨架（#3）：四个包 `packages/{contracts,io,agent,workbench}`，导入名 `agl_contracts`、`agl_io`、`agl_agent`、`agl_workbench`。`contracts` 已有 v0 最小契约（#4，Pydantic）：时间戳、带坐标系的点（`ScreenPoint`、`ClientPoint`）和换算、帧（像素属于客户区，`schema_version` 2）、事件、动作意图、JSONL 读写；还有资产清单 `agl_contracts.assets`（#8）：`assets/manifest.toml` 登记 `AGL_DATA_ROOT` 里的模型和数据集（现有 V2 锡矿模型和 `tin_ore_state_v2`），`npm run assets:verify` 校验，格式见 `assets/README.md`。`io` 已有游戏窗口探测和截屏（#5）：`agl_io.window`、`agl_io.capture`（帧来源接口，只留最新帧；默认 WGC，备用 DXcam，ADR 0010），基准测试命令 `uv run python -m agl_io`；测试用的假对象在 `agl_io.testing`。`io` 还有共用的安全输入库 `agl_io.input`（#6）：agent 和工作台的游戏输入只经过 `InputController`，它强制执行急停、人类输入时暂停、输入租约、前台和客户区检查、频率上限、带帧引用的检查，并写只追加的审计日志；`schema_version` 当时为 3。`workbench` 已有本机服务的只读部分（#7）：状态网页、MCP 工具 `get_status`、`screenshot`、`emergency_stop`，用 `uv run python -m agl_workbench` 启动，用法见 `docs/WORKBENCH.md`；它每次启动都处于急停，网页和 MCP 都不能解除；测试用的假对象在 `agl_workbench.testing`。`workbench` 还有 MCP 输入工具（#27）：`acquire_input`、`release_input`、`act`、`act_sequence`，只经过 `InputController`，返回执行前后的帧和变化区域。状态树和决策记录（#44，ADR 0012）：契约 `agl_contracts.state`（状态快照、决策记录，`schema_version` 4，没改的记录类型仍能读 3）；`agl_agent.state` 是分层状态树：窗口层（进程和窗口探测），以及 #45 的客户端层和游戏内层（`agl_agent.state.screen`，按固定区域的界面颜色判定，状态树版本 8，#60 用 N 键区域地图右侧固定按钮竖条的模板相似度判定 N 地图（参考图 `region_map_buttons.png` 在包里），提高了选角色栏位的阈值，目标名牌只在玩家名牌亮着时读；#69 用读条左侧图标和锡矿参考图 `gather_icon_tin.png` 的模板相似度区分采集读条，其他读条（召唤坐骑、站起来、技能）判新状态 `channeling`；真实画面回归测试读本机的调整集 `state_obs_tune_v5`，没有数据时跳过）；工作台的 `get_state` 返回快照并固定这一帧，`act`、`act_sequence` 必填 `snapshot_id`、`decision`、`reason`，执行前往 `AGL_DATA_ROOT/decisions/` 写决策记录，`record_decision` 记录不发输入的决定，`uv run python -m agl_workbench.reconcile` 把决策记录和审计日志按 `intent_id` 对账。决策引用的帧存盘（#55，`agl_workbench.evidence`）：引用帧存无损 PNG，`node_done` 另存前 20 秒、后 5 秒的 JPEG 片段，放在 `AGL_DATA_ROOT/frames/<运行编号>/`，上限 20 GB，`uv run python -m agl_workbench.review` 按“运行编号 + 帧编号”列出每次 `node_done` 的画面。按状态录像（#68，`agl_workbench.recorder`）：网页按钮、MCP 工具 `start_recording`/`stop_recording` 和命令行 `uv run python -m agl_workbench.record`（调 MCP 的薄客户端）共用一个组件，同一时间只录一段，从工作台已有的截屏取帧，无损 PNG 加 `frames.csv` 和 `recording.json`，放在 `AGL_DATA_ROOT/recordings/<来源>/<会话>-<序号>/`；网页写操作要页面令牌和自己的 `Origin`（ADR 0011 第 4 条）。网页共用基础模板 `base.html`（#77）：顶栏导航和每页都有的安全条（急停状态、租约、帧率、状态路径、录像，最右边“紧急停止”，片段 `/status/strip`），总览页宽屏两栏并显示诊断信息（上次收回租约的原因和帧、审计日志能否写、`frames` 用量和剩余磁盘，`get_status` 返回同样的字段）。依赖方向是 workbench → agent → io → contracts，工作台只导入 `agl_agent.state`。`agent` 另有 V2 锡矿检测模型的基线评估 `agl_agent.baseline_eval`（#33）：`uv run --group detect python -m agl_agent.baseline_eval` 在 0.01 的容差内重现旧验证集指标，固定阈值审计完全一致；加 `--dataset tin_ore_holdout_v2` 在锡矿独立测试集上评估（#64，只接受用途为 `holdout_test` 的数据集，标注规则和逐帧来源见 `docs/datasets/tin_ore_holdout_v2.md`），两份结果都在模型卡 `docs/models/tin_ore_v2.md`。实时节点检测（#87）：契约 `agl_contracts.nodes` 的 `NodeObservations`（一帧的节点：客户区像素框 `ClientBox`、类别、置信度、模型名和权重哈希、帧编号，`schema_version` 5，其他记录类型仍能读 3、4）；`agl_agent.nodes` 有检测器接口 `NodeDetector`、实时路径 `observe_frame`（BGRA 帧 → 节点观测，默认置信度 ≥ 0.25 两类都输出）、V2 的 Ultralytics 实现（只在 `detect` 组可用）和假检测器 `agl_agent.nodes.testing`；`uv run --group detect python -m agl_agent.nodes` 在锡矿独立测试集上对比实时路径和 `baseline_eval` 并实测单帧耗时；工作台还没接入，接线归 #89。跨帧判定“节点采完”（#88）：`agl_agent.node_done` 的 `NodeDoneTracker` 逐帧吃状态快照和节点观测，点击后看到 `gathering`、回到 `operable`、角色附近（客户区约 (960, 470)，半径 180 px）持续 ≥ 0.5 秒且 ≥ 2 帧没有活节点，发出 `NodeDone`（依据帧、置信度），附近还有活节点时发 `RoundEnded`；事件类型只在 `agl_agent` 内部，落盘由 #89 写成 `DecisionRecord(node_done)`。按节点标注的片段集和评测命令 `uv run --group detect python -m agl_agent.node_done`（默认独立测试集 `node_done_holdout_v1`，还没录；调整集 `node_done_tune_v1`；状态树和检测结果缓存在 `AGL_DATA_ROOT/cache/node_done/`），标注规则见 `docs/datasets/node_done.md`。还有按状态的评测 `agl_agent.state_eval`（#46）：`uv run python -m agl_agent.state_eval` 用资产清单里用途为 `holdout_test` 的测试集（默认 `state_obs_holdout_v1`；`state_obs_holdout_v2`、`state_obs_holdout_v3`、`state_obs_holdout_v4` 各评测过一次后不再是测试集，#60）和各自的 `labels.csv`，按状态报告样本数、会话数、访问数、准确率（“未知”算错）和 Wilson 区间，退出码 0 全部达标、1 有状态未达标、2 无法运行；测试集不能用来调检测要素，结果见 `docs/trials/2026-12-20-state-holdout-v2.md` 和 `docs/trials/2026-12-22-state-holdout-v3.md`。Ultralytics（AGPL-3.0，精确固定版本，Dependabot 忽略，#54）和 torch cu132 只在可选依赖组 `detect` 里，CI 和 `uv sync` 不装（`uv sync` 还会把它卸掉，再用 `--group detect` 时重新安装）；只有 `agl_agent.baseline_eval.runner` 在运行时导入 Ultralytics（`agl_agent.nodes.ultralytics_detector` 通过它拿模型）。Python 3.14 和 GPU 推理环境见 ADR 0009。

## 游戏知识

游戏怎么表现、画面上有什么，记在 `docs/game/`（#62）：按主题分文件，每条带来源标签：`[用户]`（用户说的）、`[验证 日期]`（Claude 在游戏里看到过，附证据）、`[推测]`。在游戏里新学到或验证过的知识当场写进去；用户说的记成 `[用户]`，不当成已验证。

## 开发流程

一个 Issue 一个工作树（`albion-gather-lab-<编号>`）一个 PR，主目录永远停在 `main`。只改文档的 Issue 走轻量通道（不交接、不跑 `/code-review` 和 pytest，改做 `verify:docs` 和交叉引用检查，#95）。完整规则见 `docs/WORKFLOW.md`；四个入口：`/issue` → `/start <编号>` → `/pr` → `/done <编号>`。

- `.githooks/`：拒绝在 `main` 上提交和向 `main` 推送；`npm ci` 时自动启用（`core.hooksPath`，所有工作树共用）。服务器端还有规则集 `protect-main`：合并必须经过 PR，CI 的四个任务必须通过，分支必须是最新的（`docs/WORKFLOW.md` 第 4 节）。
- `.claude/settings.json` + `scripts/claude-hooks.mjs`：在工具调用前拒绝主目录里的编辑和分支操作、推送到 `main`、合并 PR、切换 GitHub 账号；会话开始时写明会话角色（调度会话，或某个 Issue 的专属会话）。
- Codex 只作为 Claude 的助手参与，委派时遵守 ADR 0007（沙箱、不联网、不碰游戏输入工具和数据目录、由 Claude 验收和提交）。

## 常用命令

```bash
npm run verify        # 完成任何改动前都要通过：钩子检查、格式检查、工作流检查、脚本测试、Python 检查（check:py）
npm run verify:docs   # 只改文档时（轻量通道，#95）代替 verify：钩子检查、格式检查、工作流检查
npm run --silent scope # 判定本分支相对 origin/main 是否只改文档：输出 docs 或 full（scripts/change-scope.mjs，CI 共用）
npm run check:py      # 只跑 Python 检查：ruff 格式和代码检查、pyright（strict）、import-linter（ADR 0002 的依赖方向）、pytest（跳过 slow 标记的资产完整校验）
npm run assets:verify # 资产完整校验（约 10 GB 的 SHA-256，几分钟）；新增或修改模型、数据集之后运行（assets/README.md）
uv sync               # 按 uv.lock 安装工作区（/start 会调用）；解释器目录 UV_PYTHON_INSTALL_DIR 要在 AppData 之外（ADR 0009）
uv run python -m agl_workbench   # 启动工作台（状态页 http://127.0.0.1:18765；要先设置 AGL_WORKBENCH_TOKEN，见 docs/WORKBENCH.md）
uv run python -m agl_agent.state_eval   # 在状态测试集上按状态评测（完成条件 3）
npm test              # 流程脚本的测试（node:test）
npm run format        # 用 Prettier 格式化 Markdown、YAML、JSON
node scripts/workspace.mjs start <编号> <类型> <英文名>   # 为 Issue 新建分支和同级工作树（/start 会调用）
node scripts/workspace.mjs check <编号>                  # 确认当前目录是该 Issue 的工作树；提交和推送前都要运行
node scripts/workspace.mjs done <编号>                   # PR 合并后删除工作树和分支（/done 会调用）
```

## 旧项目

旧仓库是本机同级目录 `../albion_visual_gathering_agent`，已冻结，只作参考：可以阅读，不在里面修改、提交或运行会写文件的命令。只保留 V2 锡矿检测模型和它的训练数据，其余按新方案重新设计；去留和旧研究结论的参考清单见 `docs/migration-map.md`。借鉴旧代码时按本仓库结构重写，不整目录复制。

## 工程规则

- 感知代码不直接发送鼠标或键盘输入；策略只输出带类型的动作意图（ActionIntent）。
- 所有游戏输入只经过 `packages/io` 的输入库，安全限制见 ADR 0004；例外是 Claude 临时用 computer use 操作，事后告诉用户做了什么（ADR 0004 第 8 条）；输入类工具在限制全部实现并通过测试之前不放行。
- 实时记录同时带单调时钟时间戳和会话相对时间。
- 只处理最新帧，不建无界的帧队列。
- 坐标必须声明所属的坐标系（屏幕像素、客户区像素、小地图像素、地图归一化坐标等），不隐式混用。
- 视觉结果尽量保留置信度和来源。
- 不读取游戏内存，不抓取网络数据包，不绕过反作弊，不做为躲避检测而设计的功能（ADR 0001）。

## 公开仓库的内容规则（ADR 0002、0006、0008）

- 模型权重、数据集和录像不进仓库；它们放在环境变量 `AGL_DATA_ROOT` 指定的数据目录，仓库里只放清单和模型卡。
- 游戏截图可以直接贴进 Issue 和 PR，不需要遮挡或其他隐私处理。
- 不提交密钥、令牌和账号信息。
- 本机绝对路径可以写在文字里（文档、Issue、PR 正文和评论、日志、代码注释）；程序代码、配置文件和数据清单里不写死，用相对路径或环境变量（例如 `AGL_DATA_ROOT`）（ADR 0008）。
- 不复制第三方代码；需要引入时先审查许可证，并写进 Issue。
