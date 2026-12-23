# agent（`agl_agent`）

画面状态树、节点检测、评测，以及将来的规则 agent。依赖 `io` 和 `contracts`；工作台只导入 `agl_agent.state`。

## 分层状态树（#44、#45，ADR 0012）

`agl_agent.state` 是分层状态树：

- **窗口层**：进程和窗口探测。
- **客户端层和游戏内层**（#45）：`agl_agent.state.screen`，按固定区域的界面颜色判定，状态树版本 8。
  - #60：用 N 键区域地图右侧固定按钮竖条的模板相似度判定 N 地图（参考图 `region_map_buttons.png` 在包里）；提高了选角色栏位的阈值；目标名牌只在玩家名牌亮着时读。
  - #69：用读条左侧图标和锡矿参考图 `gather_icon_tin.png` 的模板相似度区分采集读条；其他读条（召唤坐骑、站起来、技能）判新状态 `channeling`。
- 真实画面回归测试读本机的调整集 `state_obs_tune_v5`，没有数据时跳过。
- 在存盘的图片上重跑状态树：`agl_agent.state` 的 `load_frame`（PNG 或 JPEG 读成一帧）和 `classify_frame`（当作窗口可见、在前台来判断）。评测、`node_done` 观测和工作台的帧详情页共用这一份（#78 时从 `state_eval.classify` 移过来，因为工作台只能导入 `agl_agent.state`）。

## 按状态的评测（#46，完成条件 3）

`uv run python -m agl_agent.state_eval` 用资产清单里用途为 `holdout_test` 的测试集（默认 `state_obs_holdout_v1`）和各自的 `labels.csv`，按状态报告样本数、会话数、访问数、准确率（“未知”算错）和 Wilson 区间。退出码 0 全部达标、1 有状态未达标、2 无法运行。

- `state_obs_holdout_v2`、`state_obs_holdout_v3`、`state_obs_holdout_v4` 各评测过一次后不再是测试集（#60）。
- 测试集不能用来调检测要素。结果见 `docs/trials/2026-12-20-state-holdout-v2.md` 和 `docs/trials/2026-12-22-state-holdout-v3.md`。

## V2 锡矿检测模型

- **基线评估**（#33）：`agl_agent.baseline_eval`。`uv run --group detect python -m agl_agent.baseline_eval` 在 0.01 的容差内重现旧验证集指标，固定阈值审计完全一致；加 `--dataset tin_ore_holdout_v2` 在锡矿独立测试集上评估（#64，只接受用途为 `holdout_test` 的数据集，标注规则和逐帧来源见 `docs/datasets/tin_ore_holdout_v2.md`）。两份结果都在模型卡 `docs/models/tin_ore_v2.md`。
- **实时节点检测**（#87）：`agl_agent.nodes` 有检测器接口 `NodeDetector`、实时路径 `observe_frame`（BGRA 帧 → 节点观测，默认置信度 ≥ 0.25 两类都输出）、V2 的 Ultralytics 实现（只在 `detect` 组可用）和假检测器 `agl_agent.nodes.testing`。`uv run --group detect python -m agl_agent.nodes` 在锡矿独立测试集上对比实时路径和 `baseline_eval`，并实测单帧耗时。输出的契约见 `docs/modules/contracts.md`。工作台还没接入，接线归 #89。

## 跨帧判定“节点采完”（#88，完成条件 3）

- `agl_agent.node_done` 的 `NodeDoneTracker` 跟一个节点，从点击开始逐帧吃状态快照和节点观测：看到 `gathering`、回到 `operable`、角色附近（客户区约 (960, 470)，半径 180 px）持续 ≥ 0.5 秒且 ≥ 2 帧没有活节点，发出 `NodeDone`（依据帧、置信度）；附近还有活节点时发 `RoundEnded`。不读节点面板。事件类型只在 `agl_agent` 内部，落盘由 #89 写成 `DecisionRecord(node_done)`。
- 评测命令 `uv run --group detect python -m agl_agent.node_done`：默认评测独立测试集 `node_done_holdout_v1`（2026-12-24 评测一次：23/24 = 95.8%，达到完成条件 3；唯一的错误是两个节点挨着时漏判，见数据卡），对测试集拒绝参数覆盖；`--dataset node_done_tune_v1` 评测调整集。状态树和检测结果缓存在 `AGL_DATA_ROOT/cache/node_done/`。片段集的布局、标注规则、判对规则和调参结果见 `docs/datasets/node_done.md`。
- 真实数据回归测试 `test_node_done_real.py` 读调整集和缓存，没有本机数据时跳过。

## 过渡看门狗（#66，v0.2 完成条件 2）

`agl_agent.watchdog` 的 `TransitionWatchdog` 计算画面停在过渡里多久。以下情况都算过渡：任何一层判成“未知”、客户端层是 `loading`、窗口层没有画面、没有新帧。

- 连续超过 15 秒（`DEFAULT_TIMEOUT_S`，参数可调）就返回一次超时。默认值依据 `recordings/i46/s6-06` 的实测：自己恢复的重连判“未知” 6.3 秒，黑屏卡住 20.3 秒（`docs/game/client.md`）。
- 超时能生成决策方为 `agent` 的 `hand_back` 决策记录。触发一次后，要等画面在新的一帧上恢复成确定状态才会再次触发。
- 时间由调用方传入（单调时钟）：每个新快照调用 `observe`，每轮调用 `check`。接进主循环、写决策日志归 #89。
- `test_watchdog_real.py` 用 `s6-06` 回放，本机没有录像时跳过。

## `detect` 依赖组（#54，ADR 0009）

Ultralytics（AGPL-3.0，精确固定版本，Dependabot 忽略）和 torch cu132 只在可选依赖组 `detect` 里，CI 和 `uv sync` 不装（`uv sync` 还会把它卸掉，再用 `--group detect` 时重新安装）。只有 `agl_agent.baseline_eval.runner` 在运行时导入 Ultralytics（`agl_agent.nodes.ultralytics_detector` 通过它拿模型）。
