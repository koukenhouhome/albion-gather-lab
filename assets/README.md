# 资产清单

模型权重、数据集和录像只放在本机数据目录（环境变量 `AGL_DATA_ROOT`，例如 `F:\agl-data`），不进仓库（ADR 0006）。仓库里只有：

- `assets/manifest.toml`：每项资产在哪里、多大、SHA-256 是多少、从哪里来；
- `assets/datasets/<编号>.files.tsv`：数据集和录像的逐文件明细；
- `docs/models/<编号>.md`：每个模型的模型卡。

代码在 `packages/contracts/src/agl_contracts/assets/`（Issue #8 的决定：清单是 agent 和工作台共用的契约，校验只用标准库）。

## 数据放在哪里

找素材先看这张表。`AGL_DATA_ROOT` 在 kou-01 上是 `F:\agl-data`（机械硬盘 HDD，2026-12-31 核实）。

| 内容                                                                                                                                          | 实际位置                                                       | 说明                                                                                             |
| --------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| 模型 `models/`、数据集 `datasets/`                                                                                                            | `AGL_DATA_ROOT`                                                | 登记在 `manifest.toml`                                                                           |
| 录像 `recordings/i46`、`i60`、`i88`                                                                                                           | 外接硬盘 `E:\agl-archive\recordings\`（2026-12-26 迁移，#187） | `AGL_DATA_ROOT\recordings\` 里同名的是目录联接（junction，指向另一个文件夹的入口），路径写法不变 |
| 录像 `recordings/i68`、`i91`、`i172`、`i180`、`i183`、`i184`、`i188`、`i190`、`i193`、`i195`、`i197`、`i199`、`i201`、`i203`、`i210`、`hover` | 外接硬盘 `E:\agl-archive\recordings\`（2026-12-31 迁移，#226） | 同上                                                                                             |
| 其他录像 `recordings/<来源>/`（包括 `i106`、`i142`）                                                                                          | `AGL_DATA_ROOT`                                                | 新录像也写在这里；来源一般是 `i` 加 Issue 编号                                                   |
| 决策日志 `decisions/`、审计日志 `audit/`                                                                                                      | 固态硬盘 `D:\agl-data-logs\`（2027-01-01 迁移，#238）          | `AGL_DATA_ROOT` 里是目录联接，见下面“日志在固态硬盘上”                                           |
| 试验记录和脚本 `trials/`、画面存盘 `frames/`、数据库 `db/`                                                                                    | `AGL_DATA_ROOT`                                                | 数据库备份在 `AGL_BACKUP_ROOT`（`docs/modules/database.md`）                                     |

**E 盘没有接上时**：表里放在 E 盘的 19 组录像在录像页里不显示，用到它们的真实画面测试（`npm run test:real`）会跳过，其余功能不受影响。接上 E 盘就恢复，不用改设置。`test:real` 里突然多出很多跳过时，先看 E 盘接上没有。盘符变了（不再是 `E:`）时目录联接会失效，把盘符改回 `E:`，或者按下面的办法重建联接。

### 日志在固态硬盘上

每次按键之前，决策要先写进磁盘并等它落盘，而按键依据的画面最多 0.3 秒旧。日志在机械硬盘上时，开打的三条记录要约 180 毫秒，常常来不及（#238）。所以 `decisions/` 和 `audit/` 放在固态硬盘上，原位置留目录联接，程序和文档里的路径不变。

| 日志在哪里                  | 写三条的中位数 | 90%      | 最长     |
| --------------------------- | -------------- | -------- | -------- |
| `D:`（NVMe 固态硬盘）       | 5 毫秒         | 6 毫秒   | 7 毫秒   |
| `F:`（SATA 机械硬盘，以前） | 188 毫秒       | 265 毫秒 | 283 毫秒 |

- 2027-01-01 在 kou-01 上用工作台自己的 `DecisionLog` 测，每种 16 次，同时往 `F:` 存画面。
- 搬的时候 28 个文件的 SHA-256 两边一致。原目录改名为 `decisions.before-20270101` 和 `audit.before-20270101`，还留在 `F:`，用户确认以后再删。
- **搬回来**：停掉工作台，用 `(Get-Item <联接>).Delete()` 删联接（不删数据），再把 `D:\agl-data-logs\` 下的目录移回原位置。
- 换新机器时：`AGL_DATA_ROOT` 本身在固态硬盘上就不需要这一步。

### 迁移记录

| 日期       | 内容                      | 从                             | 到                                | 文件数 |      大小 | 校验清单       |
| ---------- | ------------------------- | ------------------------------ | --------------------------------- | -----: | --------: | -------------- |
| 2026-12-26 | `i46`（12 月 20 日录）    | `F:\agl-data\recordings\i46`   | `E:\agl-archive\recordings\i46`   |  4,657 | 10.59 GiB | `i46.sha256`   |
| 2026-12-26 | `i60`（12 月 20–22 日录） | `F:\agl-data\recordings\i60`   | `E:\agl-archive\recordings\i60`   | 13,429 | 33.27 GiB | `i60.sha256`   |
| 2026-12-26 | `i88`（12 月 23 日录）    | `F:\agl-data\recordings\i88`   | `E:\agl-archive\recordings\i88`   |  2,742 |  7.77 GiB | `i88.sha256`   |
| 2026-12-31 | `i68`（12 月 23 日录）    | `F:\agl-data\recordings\i68`   | `E:\agl-archive\recordings\i68`   |    279 |  0.58 GiB | `i68.sha256`   |
| 2026-12-31 | `i91`（12 月 25 日录）    | `F:\agl-data\recordings\i91`   | `E:\agl-archive\recordings\i91`   |    337 |  1.00 GiB | `i91.sha256`   |
| 2026-12-31 | `i172`（12 月 26 日录）   | `F:\agl-data\recordings\i172`  | `E:\agl-archive\recordings\i172`  |  1,127 |  3.41 GiB | `i172.sha256`  |
| 2026-12-31 | `i180`（12 月 26 日录）   | `F:\agl-data\recordings\i180`  | `E:\agl-archive\recordings\i180`  |  1,027 |  2.83 GiB | `i180.sha256`  |
| 2026-12-31 | `i183`（12 月 26 日录）   | `F:\agl-data\recordings\i183`  | `E:\agl-archive\recordings\i183`  |  3,665 | 10.92 GiB | `i183.sha256`  |
| 2026-12-31 | `i184`（12 月 26 日录）   | `F:\agl-data\recordings\i184`  | `E:\agl-archive\recordings\i184`  |  2,388 |  6.53 GiB | `i184.sha256`  |
| 2026-12-31 | `i188`（12 月 26 日录）   | `F:\agl-data\recordings\i188`  | `E:\agl-archive\recordings\i188`  |  1,206 |  3.41 GiB | `i188.sha256`  |
| 2026-12-31 | `i190`（12 月 26 日录）   | `F:\agl-data\recordings\i190`  | `E:\agl-archive\recordings\i190`  |    745 |  2.09 GiB | `i190.sha256`  |
| 2026-12-31 | `i193`（12 月 26 日录）   | `F:\agl-data\recordings\i193`  | `E:\agl-archive\recordings\i193`  |  1,508 |  4.39 GiB | `i193.sha256`  |
| 2026-12-31 | `i195`（12 月 26 日录）   | `F:\agl-data\recordings\i195`  | `E:\agl-archive\recordings\i195`  |  1,213 |  3.64 GiB | `i195.sha256`  |
| 2026-12-31 | `i197`（12 月 26 日录）   | `F:\agl-data\recordings\i197`  | `E:\agl-archive\recordings\i197`  |  1,230 |  3.62 GiB | `i197.sha256`  |
| 2026-12-31 | `i199`（12 月 26 日录）   | `F:\agl-data\recordings\i199`  | `E:\agl-archive\recordings\i199`  |  2,618 |  7.55 GiB | `i199.sha256`  |
| 2026-12-31 | `i201`（12 月 27 日录）   | `F:\agl-data\recordings\i201`  | `E:\agl-archive\recordings\i201`  |  4,493 | 12.73 GiB | `i201.sha256`  |
| 2026-12-31 | `i203`（12 月 27 日录）   | `F:\agl-data\recordings\i203`  | `E:\agl-archive\recordings\i203`  |  1,759 |  4.92 GiB | `i203.sha256`  |
| 2026-12-31 | `i210`（12 月 27 日录）   | `F:\agl-data\recordings\i210`  | `E:\agl-archive\recordings\i210`  |    370 |  1.03 GiB | `i210.sha256`  |
| 2026-12-31 | `hover`（12 月 27 日录）  | `F:\agl-data\recordings\hover` | `E:\agl-archive\recordings\hover` |    571 |  1.70 GiB | `hover.sha256` |

- 做法：复制 → 两边逐个文件算 SHA-256，全部一致 → 删除 F 盘原件 → 在原位置建目录联接。第一批是 #187，第二批是 #226（16 组，共 24,536 个文件、70.36 GiB，F 盘从剩约 10 GiB 变成 78.7 GiB）。
- 校验清单（每行 `<SHA-256>  <相对路径>`）在 `E:\agl-archive\checksums\`，`AGL_DATA_ROOT\archive-checksums\` 里有一份副本。
- 没有搬 `i106` 和 `i142`：里面分别有 11.5 GiB 和 13.3 GiB 的文件和 `datasets/` 里的画面是硬链接（同一份数据的两个名字），搬走也腾不出这部分空间。**以后再迁移，先查硬链接**：

  ```powershell
  (Get-ChildItem F:\agl-data\recordings\<来源> -Recurse -File | Where-Object LinkType -eq 'HardLink' | Measure-Object Length -Sum).Sum / 1GB
  ```

- 搬到 E 盘以后仍然只有一份，没有备份（ADR 0006“后果”）。

**再迁移一组**：按上面的顺序做，在表里加一行，把校验清单放进两个位置。删除联接只删入口、不删数据：用 `(Get-Item <联接>).Delete()`，不要对联接用 `Remove-Item -Recurse`。

**搬回来**（以 `i46` 为例，先确认 F 盘空间够）：

```powershell
(Get-Item F:\agl-data\recordings\i46).Delete()
robocopy E:\agl-archive\recordings\i46 F:\agl-data\recordings\i46 /E /COPY:DAT /DCOPY:DAT
```

然后按校验清单核对，再决定删不删 E 盘的那一份。**重建联接**：

```powershell
New-Item -ItemType Junction -Path F:\agl-data\recordings\i46 -Target E:\agl-archive\recordings\i46
```

## 校验

```powershell
npm run assets:verify
uv run python -m agl_contracts.assets verify --id tin_ore_v2   # only one asset
uv run python -m agl_contracts.assets verify --data-root D:\other-data
```

在仓库根目录运行（`--manifest` 默认是 `assets/manifest.toml`，相对于当前目录）。命令只读，不改数据目录里的任何文件。

完整校验要把数据目录里约 10 GB 的文件全部重新计算 SHA-256，要几分钟，所以日常的 `npm run verify` 不跑它（Issue #76）：`npm run py:test` 用 `-m "not slow"` 跳过标了 `slow` 的测试 `tests/test_asset_manifest.py::test_real_assets_match_the_manifest`。下面这些时候要单独运行完整校验：

- 新增、修改或删除了数据目录里的模型或数据集（包括重新导出、重新标注、整理文件）之后；
- 改了 `manifest.toml` 或 `assets/datasets/*.files.tsv` 之后；
- 从别的机器或备份复制数据目录之后，或者怀疑文件损坏时。

用 `npm run assets:verify`（逐项列出问题），或者 `uv run pytest -m slow`（以 pytest 测试的形式运行同一项校验）。只改了一项资产时，可以用 `--id` 只校验它。

输出示例：

```text
data root: F:\agl-data
OK    tin_ore_v2  (models/tin_ore_v2/best.pt)
FAIL  tin_ore_state_v2  (datasets/tin_ore_state_v2)
      MISSING          datasets/tin_ore_state_v2/images/val/0e53….png
      SHA256 MISMATCH  datasets/tin_ore_state_v2/data.yaml
                         expected e8a6…
                         actual   1f0c…
2 asset(s) checked, 1 failed
```

| 退出码 | 含义                                                                         |
| -----: | ---------------------------------------------------------------------------- |
|      0 | 所有资产都在，大小和哈希一致                                                 |
|      1 | 有文件缺失（`MISSING`）、大小或哈希不一致、多出文件（`UNEXPECTED`）等        |
|      2 | 无法校验：没设 `AGL_DATA_ROOT`、数据目录不存在、清单或文件明细无效、编号未知 |

问题类型：`MISSING`（整个资产或其中一个文件不在）、`SIZE MISMATCH`、`SHA256 MISMATCH`、`UNEXPECTED`（目录资产里多出清单没有的文件）、`WRONG TYPE`（该是文件的是目录，或反过来）。

测试：`tests/test_asset_manifest.py` 的最后一个测试在设置了 `AGL_DATA_ROOT` 且资产存在时校验真实文件，否则跳过；CI 没有本地资产，只跑不依赖真实文件的测试。

## 清单格式（`schema_version = 1`）

TOML，每项资产一个 `[[assets]]` 表。未知的键、错误的类型（例如把数字写成字符串）都会被拒绝。

### 路径规则

- `path` 相对于 `AGL_DATA_ROOT`；`model_card`、`file_list` 相对于仓库根目录；`source.path` 相对于来源仓库的根目录。
- 一律用 `/` 分隔，不允许绝对路径（`C:/…`、`C:…`、`/…`、`//server/…`、`~/…`）、反斜杠、`.`、`..` 和空段（ADR 0006、ADR 0008）。
- 两项资产的 `path` 不能相同，也不能一个在另一个里面。
- 数据目录布局：`models/<编号>/`、`datasets/<编号>/`、`recordings/<编号>/`。

### 所有资产共有的字段

| 字段          | 必填 | 说明                                                                 |
| ------------- | ---- | -------------------------------------------------------------------- |
| `id`          | 是   | 编号，小写字母、数字和 `_` `.` `-`，清单内唯一                       |
| `kind`        | 是   | `model`、`dataset` 或 `recording`                                    |
| `description` | 是   | 一句话说明                                                           |
| `path`        | 是   | 在数据目录里的位置                                                   |
| `size`        | 是   | 字节数；目录资产是所有文件大小之和                                   |
| `sha256`      | 是   | 文件的 SHA-256；目录资产是树哈希（见下）                             |
| `source`      | 否   | 来源表：`repository`（仓库名）、`path`、`commit`（40 位）、`tracked` |
| `changes`     | 否   | 复制件和来源不同的地方，每条一句话（例如改了 `data.yaml`）           |

`source.commit` 是复制时来源仓库的提交；`tracked = false` 表示那个文件当时被 Git 忽略，只在本机有，提交号只说明“当时的仓库状态”，不能用它从 Git 取回文件。

### 模型（`kind = "model"`）

单个权重文件，加上它离不开的附带文件（可选）。

| 字段         | 必填 | 说明                                                                                      |
| ------------ | ---- | ----------------------------------------------------------------------------------------- |
| `model_card` | 是   | 模型卡，`docs/models/<编号>.md`；必须有训练数据、训练配置、评估结果、已知局限、许可证五节 |
| `trained_on` | 否   | 训练（含选模型用的验证）用到的数据集编号，必须是本清单里的数据集                          |
| `companions` | 否   | 模型离不开的其他文件（例如文字识别模型的字表），每项写 `path`、`size`、`sha256`，一起校验 |

### 数据集（`kind = "dataset"`）和录像（`kind = "recording"`）

一个目录，逐文件列在 `file_list` 里。

| 字段        | 必填       | 说明                                                                                          |
| ----------- | ---------- | --------------------------------------------------------------------------------------------- |
| `files`     | 是         | 文件数                                                                                        |
| `file_list` | 是         | 逐文件明细，`assets/datasets/<编号>.files.tsv`（录像用 `assets/recordings/<编号>.files.tsv`） |
| `ignore`    | 否         | 工具会在目录里生成、不算资产的文件，fnmatch 模式（`*` 也匹配 `/`），例如 `labels/*.cache`     |
| `purpose`   | 数据集必填 | `training`（训练或开发验证用过）或 `holdout_test`（从未用于训练或选模型的独立测试集）         |

`holdout_test` 的数据集不能出现在任何模型的 `trained_on` 里，清单校验会拒绝。#45 收集的独立测试集（`state_obs_holdout_v1`、`tin_ore_holdout_v1` 等）登记为 `holdout_test`。

### 文件明细和树哈希

`.files.tsv` 每行一个文件：`相对路径<TAB>字节数<TAB>SHA-256`，相对路径以资产目录为根，按路径排序，LF 换行，最后一行也有换行，没有表头。不是这个规范形式就拒绝。

目录资产的 `sha256`（树哈希）就是这份明细文本（UTF-8）的 SHA-256，所以增删或修改任何一个文件，树哈希都会变。`files`、`size`、`sha256` 必须和明细一致，这一点在 CI 里也会检查。思路和 DVC 的 `.dir` 文件相同，以后要换成 DVC 时可以直接转换。

## 登记新资产

1. 把文件放进数据目录（例如 `F:\agl-data\datasets\<编号>\`）。
2. 生成大小、哈希和明细：

   ```powershell
   uv run python -m agl_contracts.assets describe F:\agl-data\models\<编号>\best.pt
   uv run python -m agl_contracts.assets describe F:\agl-data\datasets\<编号> --ignore "labels/*.cache" --list assets\datasets\<编号>.files.tsv
   ```

3. 把输出的 `size`、`sha256`（目录还有 `files`）填进 `manifest.toml` 的新条目；模型再写一份模型卡。
4. 运行 `npm run assets:verify` 和 `npm run verify`（`verify` 不做完整校验，见上面的“校验”）。
