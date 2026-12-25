# albion-gather-lab：给 Claude Code 的项目说明

只通过屏幕画面感知的 Albion Online 采集 agent，个人学习研究项目。Claude 是开发伙伴：用工作台提供的手和眼（截屏、输入、录像）帮助开发和调试 agent；开发期还会读画面状态树、替 agent 做决策，agent 最终运行时不依赖 Claude（ADR 0001、0004、0012）。

项目和架构决定以 `docs/adr/` 为准（索引和“尚未决定”清单见 `docs/adr/README.md`）。做相关改动前先读对应的 ADR。重建初期（`v0.3` 里程碑关闭之前）决定变了就直接改原来的 ADR，并在状态行下加一行“修订”（`docs/adr/README.md`）。

## 现状

这一节只放不常变的地图；功能细节写在各模块的文档里，PR 改自己模块的文档，不改这里（#98）。进度看 GitHub 的里程碑页面，各里程碑的目标和完成条件见 ADR 0001 第 2 条。

| 包（`packages/`） | 导入名          | 负责什么                                                           | 详细说明                                                  |
| ----------------- | --------------- | ------------------------------------------------------------------ | --------------------------------------------------------- |
| `contracts`       | `agl_contracts` | 共用的数据契约（Pydantic）、JSONL 读写、资产清单                   | `docs/modules/contracts.md`、`assets/README.md`           |
| `io`              | `agl_io`        | 游戏窗口、截屏、安全输入库 `InputController`（ADR 0004、0010）     | `docs/modules/io.md`                                      |
| `agent`           | `agl_agent`     | 分层画面状态树、节点检测、评测，将来的规则 agent（ADR 0012）       | `docs/modules/agent.md`、`docs/models/`、`docs/datasets/` |
| `workbench`       | `agl_workbench` | 本机服务：状态网页、MCP 工具、决策记录、画面存盘、录像（ADR 0011） | `docs/WORKBENCH.md`                                       |

- 依赖方向是 workbench → agent → io → contracts（import-linter 检查，ADR 0002）；工作台从 agent 只导入公开接口（`agl_agent.state`、托管的规则 agent `agl_agent.policy` 和节点检测器），不导入评测工具（ADR 0012 第 9 条）。
- 流程工具从 Wakarito 移植（ADR 0003）；Python 3.14 和 GPU 推理环境见 ADR 0009；模型和数据集放在 `AGL_DATA_ROOT`，仓库里只有清单和模型卡（ADR 0006）。
- 实验和评测记录在 `docs/trials/`，游戏知识在 `docs/game/`。

## 游戏知识

游戏怎么表现、画面上有什么，记在 `docs/game/`（#62）：按主题分文件，每条带来源标签：`[用户]`（用户说的）、`[验证 日期]`（Claude 在游戏里看到过，附证据）、`[推测]`。在游戏里新学到或验证过的知识当场写进去；用户说的记成 `[用户]`，不当成已验证。

## 开发流程

默认一个 Issue 一个工作树（`.claude/worktrees/<编号>`，#156）一个 PR，满足条件的几个 Issue 可以共用（#115，`docs/WORKFLOW.md` 第 2 节）；主目录永远停在 `main`。建 PR 之前做多少验证按风险分级（只改文档、从简、标准、完整，#148）：脚本按文件给最低级别，用户能把“标准”降成“从简”，“完整”不能降。完整规则见 `docs/WORKFLOW.md`；四个入口：`/issue` → `/start <编号>` → `/pr` → `/done <编号>`；不知道下一步做什么时用只读的 `/next`（#116）。

- `.githooks/`：拒绝在 `main` 上提交和向 `main` 推送；`npm ci` 时自动启用（`core.hooksPath`，所有工作树共用）。服务器端还有规则集 `protect-main`：合并必须经过 PR，CI 的四个任务必须通过，分支必须是最新的（`docs/WORKFLOW.md` 第 4 节）。
- `.claude/settings.json` + `scripts/claude-hooks.mjs`：在工具调用前拒绝主目录里的编辑和分支操作、推送到 `main`、合并 PR、切换 GitHub 账号；会话开始时写明会话角色（调度会话，或某个 Issue 的专属会话）。
- Codex 只作为 Claude 的助手参与，委派时遵守 ADR 0007（沙箱、不联网、不碰游戏输入工具和数据目录、由 Claude 验收和提交）。

## 常用命令

```bash
npm run --silent scope # 本分支相对 origin/main 的最低验证级别：docs、light、standard、full，并列出原因（scripts/change-scope.mjs，CI 共用）；每一级做什么见 docs/WORKFLOW.md 第 2 节“验证分级”
npm run verify        # 全部自动检查：钩子检查、格式检查、工作流检查、脚本测试、Python 检查（check:py）；“完整”级必须在本机跑
npm run verify:static # verify 去掉脚本测试和 pytest：“从简”和“标准”级用，再加改到的测试
npm run test:real     # 本机跑全部真实画面测试（*_real.py，约 2 分钟）：CI 上全部跳过；要 AGL_DATA_ROOT，不要和 verify 同时跑
npm run verify:docs   # 只改文档时（轻量通道，#95）：钩子检查、格式检查、工作流检查、Markdown 里 Python 代码块的格式
npm run check:py      # 只跑 Python 检查：ruff 格式和代码检查、pyright（strict）、import-linter（ADR 0002 的依赖方向）、pytest（跳过 slow 标记的资产完整校验）
npm run assets:verify # 资产完整校验（约 10 GB 的 SHA-256，几分钟）；新增或修改模型、数据集之后运行（assets/README.md）
uv sync               # 按 uv.lock 安装工作区（/start 会调用）；解释器目录 UV_PYTHON_INSTALL_DIR 要在 AppData 之外（ADR 0009）
uv run python -m agl_workbench   # 启动工作台（状态页 http://127.0.0.1:18765；要先设置 AGL_WORKBENCH_TOKEN，见 docs/WORKBENCH.md）
uv run python -m agl_agent.state_eval   # 在状态测试集上按状态评测（完成条件 3）
npm test              # 流程脚本的测试（node:test）
node scripts/repo-status.mjs   # 只读：以 JSON 输出 PR、Issue、工作树和里程碑的状态（/next 会调用，#116）
npm run format        # 用 Prettier 格式化 Markdown、YAML、JSON
node scripts/workspace.mjs start <编号> <类型> <英文名> [--with <编号>,…]   # 核对账号和 Issue，新建分支和 .claude/worktrees 里的工作树，装依赖并指派（/start 会调用）
node scripts/workspace.mjs check <编号>                  # 确认当前目录是该 Issue 的工作树；提交和推送前都要运行
node scripts/workspace.mjs done <编号>... [--dry-run]    # PR 合并后删除工作树和分支；--dry-run 只检查（/done 会调用）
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
