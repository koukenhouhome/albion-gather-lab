# 读出当前配装（`agl_agent.gear.reading`）

把几件装备的详情面板（`gear/details`）和技能资料（`gear/skills`）对起来，得到“哪个键上是哪个技能”（#265，属于 #249）。只整理读到的结果，不点击，也还没有接进战斗规则：规则现在用的是写死的 `WORN`，接入在 #256。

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

## 检查过的

2027-01-01 的 4 张真实详情画面，拼出来和 `WORN` 完全一致，没解锁的正好是灼热烈焰和火炮。4 张都是坏掉的装备，正常装备的还没有见过。
