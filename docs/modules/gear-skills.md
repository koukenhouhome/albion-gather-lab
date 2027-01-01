# 技能资料表（`agl_agent.gear.skills`）

现在这套装备（火焰法杖、牧师长袍、牧师风帽、士兵长靴）**全部可选**的技能：做什么用、怎么放、多久能再放、花多少能量（#250）。资料在 `packages/agent/src/agl_agent/gear/skills.toml`，读取和检查在同目录的 `skills.py`。

> 一句话：想知道“R 键可以选哪些技能、哪个能保命”，问这张表，不要把数值写死在规则里。

放技能的规则用它决定怎么放（#254，`docs/modules/agent.md`“先用技能，再按空格”）；每个键现在是哪个技能写在同目录的 `loadout.py`。读画面不在这里（#251、#252）。

## 怎么用

```python
from agl_agent.gear.skills import Use, skill_book
from agl_contracts import FightKey

book = skill_book()  # 读一次，之后用缓存
book.skill("LIFESAVIOR").cooldown_s  # 按编号：45
book.on_key(FightKey.SKILL_R)  # 按键：R 可选的 3 个技能
book.with_use(Use.IMMUNITY)  # 按用途：能免疫伤害的技能
book.offered_by("T6_SHOES_PLATE_SET1")  # 一件装备的全部技能，顺序和详情面板一样
```

编号是游戏数据里的名字。查不到时抛 `KeyError`；表写错时 `load_skills` 抛 `SkillsError`，写明哪一条、什么问题。

## 字段

每个字段的含义写在 `skills.py` 的说明里，这里只写容易用错的：

- **数值是基础值，不是游戏里看到的数**。伤害、吸收量、治疗量和能量（`energy`）随物品变大，`scales = true`；时间、距离、冷却和能量比例（`energy_share`）不变。`scales` 不写表示不知道。

  | 物品                       | 倍数（游戏里的数 ÷ 基础值） | 依据                              |
  | -------------------------- | --------------------------- | --------------------------------- |
  | 法杖，2026-12-29           | 约 2.72                     | Q、W、E 的伤害和能量，10 个数一致 |
  | 同一把法杖坏掉，2027-01-01 | 约 2.16                     | “烈火燎原”的 3 个伤害和能量       |
  | 风帽（护盾）               | 约 2.06                     | 192 → 395                         |
  | 长靴（治疗）               | 约 1.63                     | 57.6 → 94                         |

- **施放时间 `cast_s` 是没有加速时的**：火焰箭 0.8 秒，在游戏里是 0.58 秒。
- **`amounts` 里同一种的几条不能直接相加**：`against` 分开写对野怪和对玩家；`channelled_s` 是引导到这么久时的值，只取一条；`when` 是附加条件。
- **`aims`**：`target` 要先选中目标；`ground` 点一个位置；`direction` 只看方向，点远点近都一样；`self` 按下就生效。写了几个时，任选一个。
- **`uses`**：主要用途写在最前面。“冰霜护盾”算 `shield`，但它只减伤，不吸收。

## 来源和核对

- 数值：公开数据 `ao-data/ao-bin-dumps` 的 `items.xml`、`spells.xml`；版本（提交号）写在表的开头。这个仓库没有写许可证，所以只手写需要的数，不放原文件（#249）。
- 中文名：同一个仓库的 `localization.json`（游戏自己的中文文本）。看过截图的 7 个技能和 4 件装备，名字和游戏里一字不差。
- 有游戏截图的 7 个技能（`sources` 里写着截图），冷却、能量、距离、时间和数值逐项对过，见 `test_gear_skills.py` 的 `SHOWN`。**其余技能只有公开数据，没有在游戏里核对过**。

## 加一件新装备

1. 下载上面三个文件到仓库外面。
2. 在 `items.xml` 里按编号（带等级，例如 `T6_HEAD_CLOTH_SET2`）找 `craftingspelllist`；写着 `reference` 时，去它指的那件装备里找。`slots` 的 1、2、3 是 Q、W、E；没有键的是被动技能。
3. 在表里加一段 `[[item]]`，`skills` 按键排（武器先 Q，再 W、E，最后被动），同一个键内保持文件里的顺序：和详情面板从左到右一致。
4. 每个还没有的技能加一段 `[[skill]]`：在 `spells.xml` 里按编号找。伤害常常在它引用的另一个技能里（`spell="…"`、`effect="…"`），要跟过去看。
   - 引导时间 = 第一次的延迟 +（次数 − 1）× 间隔。
   - 不知道的字段不写，不猜。
5. 在游戏里把鼠标停在技能上截图，和表对一遍：把截图写进 `sources`，在测试的 `SHOWN` 里加一条。
6. 新的部位（例如副手、披风）先在 `skills.py` 里加两处：`SLOT_KEYS` 写明它的键，`GearItem.slot` 加上它的名字。
7. 运行 `uv run --locked pytest packages/agent/tests/test_gear_skills.py`。

别的等级的同一件装备要另加一段 `[[item]]`（技能可以共用）：低等级可选的技能可能更少。
