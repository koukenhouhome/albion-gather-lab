# 读出当前配装（`agl_agent.gear.reading`）

把几件装备的详情面板（`gear/details`）和技能资料（`gear/skills`）对起来，得到“哪个键上是哪个技能”（#265，属于 #249）。这个模块只整理读到的结果，不点击；也还没有接进战斗规则：规则现在用的是写死的 `WORN`，接入在 #256。

```python
from agl_agent.gear.details import read_details
from agl_agent.gear.reading import read_item, worn_loadout

readings = [read_item(read_details(frame, recognizer)) for frame in frames]  # one frame per item
worn = worn_loadout(readings)
worn.loadout  # a key that was not read is missing, and the rules leave it alone
worn.unlocked  # for agl_agent.gear.advice.advise
worn.problems  # why something was not read
```

- **怎么对应**：资料表里每件装备的技能按面板的顺序排列，所以“第几行第几个”就是哪个技能。`ItemReading.cells` 反过来给出每个技能在第几行第几个，换技能时用来找点击位置。
- **认装备靠名称**（要 `ocr` 依赖组），必须和资料表的中文名一字不差；换了等级或换了装备，要先在 `skills.toml` 里加上。
- **对不上就说不知道**，并写明原因：没滚到顶部、被说明框挡住、名称没读出来、不在资料表里、槽位不符、键名没认出来、格数不对、选中的不是正好一个。

## 一次读完全身（`read_gear`）

工作台的 MCP 工具 `read_gear`（`agl_workbench.gear_round`，#267）把上面的步骤连起来：按 I 开背包 → 依次点武器、胸甲、头盔、鞋子的格子 → 滚到顶部、读详情 → 关详情、关背包。返回每个键上的技能、能选的技能、没读出来的原因。

- **不改任何东西**：只点格子的正中和详情的关闭按钮；落在“卸下”按钮上的点击会被拒绝。
- **和别的输入一样受保护**：每一步都是 `Workbench.act`，要有租约，有决策记录。每步之前重新看画面；有人攻击、租约没了、面板没有按预期打开，就停下，并在 `stopped` 里写原因。`panels_closed` 为 false 时，面板可能还开着。
- **在游戏里跑过一次**（2027-01-01，运行 `20270101-203753-075c`）：6.2 秒走完，面板全部关好，R 和 D 读对；E 和 F 没读出来，因为详情面板打开时会逐渐放大，那一刻比正常小约 2%，键名对不上。之后改成“没读全就继续看，最多 2.5 秒”，改过的还没有在游戏里跑。

## 检查过的

2027-01-01 的 4 张真实详情画面，拼出来和 `WORN` 完全一致，没解锁的正好是灼热烈焰和火炮。那 4 张都是坏掉的装备。同一天修好以后的武器和胸甲各一张，在写完规则之后才看，技能全部认对（#267）；只有“耐久度：100%”因为识别框太窄没读出来，已修。修好的装备，“重量”一行识别把握不够，答“不知道”。
