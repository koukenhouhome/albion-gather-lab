# 2026-12-19 实地观察 3：用状态树版本 2 读状态、做决定（验收标准 5）

- Issue：#45（验收标准 5）
- 被测代码：`50d9859`（#45 分支，状态树版本 2：客户端层和游戏内层，`agl_agent.state.screen`）。工作台从 #45 的工作树重新启动，运行编号 `20261219-103940-bab8`。
- 时间：2026-12-19 10:40–10:42（本地时间），Fractured Ground（III），白天。
- 监督：用户在场。Claude 没有用 computer use；所有输入都经过工作台，每一步都先 `get_state`，按快照里的状态决定。

## 过程

| 快照 | 判定（`window → client → game`）        | 依据（检测要素的值）                         | 决定                             | 结果       |
| ---- | --------------------------------------- | -------------------------------------------- | -------------------------------- | ---------- |
| `/0` | `visible → in_game → operable`（0.994） | 名牌 0.826，无遮挡、无采集条、无目标框       | 按 `i` 打开背包，验证遮挡判定    | `executed` |
| `/1` | `visible → in_game → occluded`（1.0）   | `inventory_panel` 1.0                        | 按 `i` 关闭背包                  | `executed` |
| `/2` | `visible → in_game → operable`（0.994） | 同 `/0`                                      | 点左侧锡矿 (605, 458)            | `executed` |
| `/3` | `visible → in_game → gathering`（1.0）  | `gather_bar_rail` 1.0                        | `wait`：采集中不发输入           | —          |
| `/4` | `visible → in_game → operable`（0.994） | `gather_bar_rail` 0，节点只剩轮廓、“锡矿 +3” | `node_done`（依据帧 4334、4918） | —          |
| `/5` | `visible → in_game → operable`（0.994） | 同 `/0`                                      | 点下方锡矿 (915, 640)            | `executed` |
| `/6` | `visible → in_game → gathering`（1.0）  | `gather_bar_rail` 1.0                        | `wait`                           | —          |
| `/7` | `visible → in_game → operable`（0.994） | `gather_bar_rail` 0，节点只剩轮廓、“锡矿 +3” | `node_done`（依据帧 5759、6258） | —          |

- 8 个快照都判对了，没有出现“未知”，`tree_version` 是 2。其中 `/0`、`/2`、`/4`、`/7` 带了画面，Claude 看图核对过；`/1`、`/3`、`/5`、`/6` 没取画面，依据是前一步动作的结果（背包打开时右侧变化 19%，点矿后采集条的导轨值为 1.0）。
- 两个节点都是刚重新长出来的，各只有一轮可采（“锡矿 +3”），所以从 `gathering` 回到 `operable` 很快。这正是实地观察 2 里用户说的情况：节点采完不一定经过 9 → 6 → 3 → 0。
- 判定“节点采完”现在的依据是“状态从 `gathering` 回到 `operable`，同时节点只剩轮廓或残桩”。后一半仍是 Claude 看画面判断的；节点本身是观测（ADR 0012 第 1 条），检测它要靠 V2 模型或后续的检测要素。

## 对账

```powershell
uv run python -m agl_workbench.reconcile --from 2026-12-19
```

`matched: 42`，`audit only: 0`，`decisions only: 0`，`duplicate intent ids: 0`，`decisions without input: 9`，退出码 0。42 条包括实地观察 1、2 的 38 条和这次的 4 条输入；不发输入的决定共 9 条（这次 2 条 `wait`、2 条 `node_done`）。

## 结论

- 验收标准 5 完成：Claude 通过 `get_state` 读状态做决定，每次 `act` 都有决策记录，不发输入的决定用 `record_decision` 记录，对账无多余条目。
- 这次之后，代码审查把状态树改成版本 3（有目标框时优先判“有目标”；背包改按装备栏右侧的边框判定）。这次实测用的是版本 2，`operable`、`occluded`（背包空格很多）、`gathering` 的判定在版本 3 下不变。
- 这次只覆盖了游戏内层的 `operable`、`occluded`、`gathering`。客户端层（登录、角色选择、加载）和 `engaged` 只在调整用数据集上验证过，真机上还没走一遍；按状态的准确率在 #46 的测试集上评测。
