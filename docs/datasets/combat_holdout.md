# 数据卡：combat_holdout（战斗状态、挨打和血量数字的独立测试集）

- 用途：独立检验 `agl_agent.state.combat`（战斗读数，#134、#135），对应 #142（v0.3 集中进游戏的录制和实测）的标准 1–3。
- 状态：**`combat_holdout_v1` 还没有录**。工具和规则在录制之前定下（2026-12-25），录完以后不改规则。
- **只有白天**：原来要求白天和夜晚都有。用户 2026-12-26 决定不等夜晚，先用白天的数据评测；夜晚以后单独录一份、单独评测。这一条在评测之前改（`check` 仍然列出夜晚有几段，但不再要求）。`v1` 的结论只适用于白天。
- 要录什么、怎么录：[进游戏清单](../trials/v03-in-game-checklist.md)。
- 数据放在 `AGL_DATA_ROOT\datasets\combat_holdout_v1\`，仓库里只有清单条目和这份说明（ADR 0006）。

## 目录布局

```text
<dataset>/
  clips.csv        clip, session, source, first_file, last_file, lighting, avatar, note
  situations.csv   clip, start_frame, situation, target, creature, mounted, note
  hits.csv         clip, frame, hp_before, hp_after, note
  figures.csv      clip, frame, hp, mp, target_hp, target_mp, note
  <clip>/
    frames.csv     和录像里的一样
    <帧文件>       1920×1080 的无损 PNG，和录像共用磁盘空间（硬链接）
```

帧编号一律用 `frames.csv` 的 `frame_id`，拼图上每一格左上角写的就是它。读法和检查在 `agl_agent.combat_eval.labels`，任何一处不对都会逐条列出。

## 标注步骤

标注时**只看画面，不看程序的判断**：下面 1–5 步的命令都不运行被检验的代码。标注期间也不看 `/live` 页面和决策记录。

1. 新建数据集目录，写 `clips.csv`：一行一个片段。`source` 是相对于 `AGL_DATA_ROOT` 的录像目录；`first_file`、`last_file` 留空表示整段；`lighting` 写 `day`、`dusk` 或 `night`；`avatar` 给头像起个名字，**按录制时间排序，第一行的头像算“原来的头像”**。一个片段里只能有一个头像，换头像的地方要切开。
2. 生成片段，再画拼图。先看整幅画面，确认没有登录画面（上面有账号邮箱，不能进数据集）：

   ```powershell
   uv run python -m agl_agent.combat_eval build F:\agl-data\datasets\combat_holdout_v1
   uv run python -m agl_agent.combat_eval sheets F:\agl-data\datasets\combat_holdout_v1 --whole --every 20
   uv run python -m agl_agent.combat_eval sheets F:\agl-data\datasets\combat_holdout_v1
   ```

   拼图在 `AGL_DATA_ROOT\staging\combat_labels\`，每张 36 格，约 9 秒。没有战斗的长段可以先用 `--every 4` 粗看，再用 `--first`、`--last` 细看变化的地方。

3. 填 `situations.csv` 和 `hits.csv`（规则见下）。
4. 由程序按固定规则选出要读数字的帧，并画出放大的拼图：

   ```powershell
   uv run python -m agl_agent.combat_eval pick F:\agl-data\datasets\combat_holdout_v1
   ```

5. 照着放大的拼图填 `figures.csv`，然后检查，看还缺什么：

   ```powershell
   uv run python -m agl_agent.combat_eval check F:\agl-data\datasets\combat_holdout_v1
   ```

6. 换一个人（或另一个子代理）抽查，改完后登记进 `assets/manifest.toml`（`purpose = "holdout_test"`，步骤见 `assets/README.md`），**提交**。标注在评测之前提交，提交历史就是证据。

### situations.csv：从哪一帧起变成什么

一行管到同一片段的下一行为止，所以只写变化的地方。每个片段的第一行从片段的第一帧开始。

| `situation` | 画面上是什么                                               |
| ----------- | ---------------------------------------------------------- |
| `no_target` | 玩家名牌在，没有目标框，头像没有橙色光圈                   |
| `selected`  | 有目标框，头像没有橙色光圈                                 |
| `fighting`  | 玩家头像有橙色光圈，有没有目标框都算                       |
| `hidden`    | 左上角的玩家名牌看不到或被压暗（大地图、加载画面）。不计分 |
| `unclear`   | 真的看不出来，`note` 必填。不计分                          |

- `target`：有没有目标框（`yes` / `no`）。战斗中目标框消失或出现时另起一行。
- `creature`：目标框上的名称；没有目标框时留空。换了目标也另起一行。
- `mounted`：是否骑着马。
- 目标框或光圈正在淡入时，以第一次能看见的那一帧为准。

### hits.csv：每次挨打

- 一行是一次“玩家血量变小”：`frame` 是第一次显示较小数字的那一帧，`hp_before`、`hp_after` 是前后的数字。
- 以数字为准，不看头像有没有变红。两帧之间连挨两下时只看得到一次变化，写一行。
- 换装备让血量上限变化时不算。
- 片段的第一帧不能是挨打：前面没有画面可比。切片段时从挨打之前几秒开始。

### figures.csv：数字

- 帧由 `pick` 选好，不增不减。照画面写成 `当前值/上限`，例如 `2278/2307`；没有目标框时后两格留空。
- 人眼也看不清时写 `?`，并在 `note` 里写原因。它不计分。

## 哪些帧计分

由标注推出来，标注的人和被检验的程序都不能挑：每一行 `situation` 最多取 5 帧，均匀分布，间隔至少 2 秒，**开头 1 秒不取**。

开头 1 秒不取，是因为程序要连续 3 次读到同一个新上限才采用，录像每秒 4 帧时要 0.5 秒，正式运行只要 0.1 秒。这段时间的表现在报告的“every frame”表里，没有藏起来。

## 怎么算对

| 项目     | 规则                                                                                                          | 达标                         |
| -------- | ------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| 状态     | 计分帧上程序的判断和标注相同；“未知”算错                                                                      | 三种各 ≥ 20 个样本，各 ≥ 95% |
| 挨打     | 程序的事件和标注相差不超过 0.5 秒，一对一，最近的先配对。多报的和掉血量不对的逐个列出，不影响达标，但写进结论 | ≥ 30 次，一次不漏            |
| 数字     | 当前值和上限都对才算对；“未知”算没读对。读错又没说“未知”的逐个列出                                            | ≥ 200 处，≥ 99%              |
| 换头像后 | 单独一份报告，**不计入上面三项**。换头像后的第一个片段沿用旧头像的基准，和真实使用时一样                      | 只报告                       |

每个片段用一个新的 `CombatWatcher`，基准头像按录制顺序传下去。

## 只评测一次

```powershell
uv run python -m agl_agent.combat_eval run combat_holdout_v1
```

- 只接受资产清单里用途为 `holdout_test` 的数据集，并先核对全部文件的哈希。
- 工作树里有没提交的改动就拒绝：记录里的提交号必须能说明考的是哪一版代码和标注。
- 标注不够（例如挨打不到 30 次）时不评测，机会留着，补录以后再来。
- 开始判断之前，先在 `AGL_DATA_ROOT\trials\combat_eval\combat_holdout_v1.jsonl` 写一行：时间、提交号、数据集哈希、检测程序版本；结束时再写一行结果。中途崩溃也留有记录。完整报告存在同一个目录的 `combat_holdout_v1-run1.txt`。
- 已有记录就拒绝再跑。确实要重跑时用 `--again "原因"`，报告会写明“不是第一次，不算独立结果”。
- 没有达标时：另开 Issue 修，再录新的测试集，不改这次的标注重新评分（#142 的决定）。

退出码：0 达标；1 没达标，或者标注还不够；2 不能运行。

## 和正式运行的差别

录像每秒 4 帧，工作台每秒约看 20 次，所以报告里的时间表现比实际差、也比实际粗：

- 光圈要连续看到 2 次才算战斗中：录像里晚 0.25 秒，正式运行晚约 0.05 秒。
- 相隔不到 0.25 秒的两下合成一次；正式运行多半能分开。
- 头像变红只有约 0.25–0.5 秒，可能落在两帧之间，影响置信度，不影响按数字判断的挨打。

所以这个测试集证明的是“看得对不对”，不是“每秒 20 次时快不快”。

## 试跑（2026-12-25，不是成绩）

用看过的旧录像 `recordings/i106/s20-04`、`s24-22`（从第 100 个文件开始）按上面的步骤走了一遍，共 190 帧，放在 `AGL_DATA_ROOT\staging\i142-rehearsal\`：

```powershell
uv run python -m agl_agent.combat_eval rehearse F:\agl-data\staging\i142-rehearsal
```

- 状态 20/20，挨打 10/10（掉血量全对，没有多报），数字 58/58。
- **只证明工具能用**：这两段是调规则时用过的，而且没有“只选中”的计分帧、夜晚、骑马、目标丢失和换头像。退出码是 1，因为样本不够。
- `rehearse` 不写评测记录，所以 `AGL_DATA_ROOT\datasets\` 里只有登记为 `training` 的数据集能用它：测试集标完、还没登记时也会被拒绝。

## 已知的不足

- 一个账号、一个角色；头像边框只有一种。
- “只选中”的数字大多是满血，重复多。报告会写明有几个不同的数字。
