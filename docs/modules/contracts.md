# contracts（`agl_contracts`）

各包共用的数据契约（Pydantic），不依赖其他包。改了记录格式就要升 `schema_version`，读旧版本的兼容范围写在下面。

## 现有内容

- **v0 最小契约**（#4）：时间戳、带坐标系的点（`ScreenPoint`、`ClientPoint`）和换算、帧（像素属于客户区，`schema_version` 2）、事件、动作意图（ActionIntent）、JSONL 读写。
- **输入审计**：`agl_io.input` 的审计记录用的版本当时为 3（#6）；切到前台加了审计类型 `focus`，`schema_version` 6（#39）；审计记录加可选字段 `pid`（写记录的进程，ADR 0013），`schema_version` 7（#29），没有 `pid` 的旧记录照样能读。
- **状态快照和决策记录**（#44，ADR 0012）：`agl_contracts.state`，`schema_version` 4，没改的记录类型仍能读 3。
- **节点观测**（#87）：`agl_contracts.nodes` 的 `NodeObservations`，一帧的节点：客户区像素框 `ClientBox`、类别、置信度、模型名和权重哈希、帧编号；`schema_version` 5，其他记录类型仍能读 3、4。
- **战斗读数**（#134、#135）：`agl_contracts.combat`。`HudReading` 是看一次左上角的结果：没有目标、只选中还是战斗中（`Situation`），光圈、变红，玩家和目标的 HP、MP（`Gauge`：两个数字，或者为什么读不出），目标等级。`HitEvent` 是一次挨打，`AvatarBaseline` 是一张基准头像的说明。都是新增的记录类型，旧的记录类型没有变，所以 `schema_version` 仍是 7。
- **反击影子的记录**（#139）：`agl_contracts.fight`。`FightDecision` 是规则的一条打算：规则名、想按的键（`FightKey`）、是不是停手、目标是什么状态（`TargetStanding`：已确认、候选、不认识），带当时 `HudReading` 的完整副本。`FightAct` 是从血条推断的用户动作：放了技能（能量下降）、目标掉血。它们没有 `intent_id`，不是决策记录。也是新增类型，`schema_version` 仍是 7。
- **当前地图**（#92）：`agl_contracts.zone` 的 `ZoneReading`，一帧画面里小地图下方那一行读出的结果：地图名、等级、置信度、来源，或者为什么不知道（`ZoneProblem`）。新增的记录类型，`schema_version` 仍是 7。
- **资产清单**（#8）：`agl_contracts.assets`。`assets/manifest.toml` 登记 `AGL_DATA_ROOT` 里的模型和数据集（V2 锡矿模型、`tin_ore_state_v2` 等），`npm run assets:verify` 校验，格式见 `assets/README.md`。

## 版本号

`SCHEMA_VERSION` 目前是全仓库一个数，并行的 PR 都升它时会冲突（#98 的现状：PR #93 和 PR #97 都从 4 升到 5，后者合并 main 时改成 6）。按记录类型分别管理版本号属于本模块的设计，需要时另开 Issue。
