# 本机数据库（`agl_workbench.db`）

怪物、玩家和遭遇的资料存在一个 SQLite 文件里（#137）。为什么用 SQLite、什么进数据库、谁能写，见 ADR 0014；这里写怎么用、怎么维护。

> 一句话：工作台自己建库、自己升级、每天自动备份；你要做的只有设一次备份位置，出问题时运行 `restore`。

## 第一次使用：设置备份位置

备份要放在**另一块硬盘**上，位置写在用户环境变量 `AGL_BACKUP_ROOT` 里（绝对路径），文件夹不用先建：

```powershell
[Environment]::SetEnvironmentVariable('AGL_BACKUP_ROOT', 'E:\agl-backup', 'User')
```

然后重启终端和 Claude 桌面应用（已经在运行的程序看不到新的环境变量），再启动工作台。第一次启动会建好数据库并做当天的备份。

- 没有设置，或者备份盘没接上时，工作台照常运行，总览页“要处理的问题”里“数据库”一行标红，说明原因和怎么处理。
- kou-01 上 `F:`（数据目录）是内置硬盘，`E:` 是外接的 USB 硬盘，两者是不同的物理硬盘（2026-12-25 查过）。`E:` 没接上的那天就没有自动备份。

## 文件在哪里

```text
<AGL_DATA_ROOT>\db\agl.db                          数据库
<AGL_DATA_ROOT>\db\agl.db-wal、agl.db-shm           工作台运行时才有：还没并进 agl.db 的写入
<AGL_DATA_ROOT>\db\agl.db.lock                     写入锁，一直在，不用管
<AGL_DATA_ROOT>\db\images\<前两位>\<校验值>.png      头像和名称图片，按内容命名，相同的只存一份

<AGL_BACKUP_ROOT>\agl-20261225-013045-i127.db      备份，一个完整的数据库文件
<AGL_BACKUP_ROOT>\agl-20261225-013045-i127.json    它的说明
<AGL_BACKUP_ROOT>\images\…                         图片的备份，所有备份共用，只增加不删除
```

**不要用资源管理器复制 `agl.db` 当备份。** 工作台运行时，最近的写入在 `agl.db-wal` 里，只复制 `agl.db` 会丢数据，甚至连表都没有（#137 实测）。用下面的 `backup` 命令。

## 命令

在仓库（或某个工作树）的目录里运行：

```powershell
uv run python -m agl_workbench.db status                             # 版本、各表记录数、最近的备份
uv run python -m agl_workbench.db backup                             # 马上备份，工作台可以开着
uv run python -m agl_workbench.db backup --reason issue --issue 127  # 文件名带 Issue 编号
uv run python -m agl_workbench.db list                               # 列出备份，最新的在上面
uv run python -m agl_workbench.db check                              # 检查数据库和图片有没有损坏
uv run python -m agl_workbench.db check <备份文件名>                  # 检查一份备份
uv run python -m agl_workbench.db restore <备份文件名>                # 恢复，要先停掉工作台
uv run python -m agl_workbench.db migrate                            # 建库或升级，要先停掉工作台
uv run python -m agl_workbench.db docs                               # 改了表结构后，重新生成本文的字段说明
```

- 退出码：0 完成；1 被拒绝、失败，或者 `check` 发现问题；2 参数错误，或者没有设置环境变量；3 还没有数据库。
- 几个 Issue 一起备份：`--issue 81 116`，文件名用第一个，其余写进说明文件。
- `--if-changed`：最新的一份备份（不算每天自动的，它们以后会被删掉）和现在的内容完全相同时跳过（退出码仍是 0）；那一份已经损坏或缺图片时照常备份。`/done` 用它，避免一天收尾几次就多出几份一样的备份。
- `--data-root <目录>`、`--backup-root <目录>` 代替环境变量，写在命令名前面，例如 `python -m agl_workbench.db --backup-root D:\tmp list`。
- `migrate` 平时用不到：工作台启动时会自己做。

## 备份

### 什么时候备份

| 时机                                               | 文件名结尾          | 会不会自动删   |
| -------------------------------------------------- | ------------------- | -------------- |
| 每天第一次启动工作台                               | `-daily.db`         | 只留最近 30 份 |
| 你要求时（运行 `backup`，或者让 Claude 做）        | `-manual.db`        | 不删           |
| Issue 收尾（`/done` 自动做，内容没变就跳过，#138） | `-i<编号>.db`       | 不删           |
| 升级表结构之前，必须成功才会升级                   | `-pre-v<新版本>.db` | 不删           |
| 恢复之前，给当时的数据库留一份                     | `-pre-restore.db`   | 不删           |

文件名是 `agl-<年月日>-<时分秒>-<原因>.db`，用本机时间。

自动删除只认“名字和说明文件都写着是每日备份”的文件；手工放进去的文件、没有说明文件的备份、图片都不删。不要的备份可以自己删，`.db` 和同名的 `.json` 一起删。

### 备份时做了什么

1. 用 SQLite 的在线备份接口复制到临时文件（名字以 `.partial` 结尾），工作台可以照常写入。
2. 检查副本：完整性检查（integrity check，文件内部有没有损坏）和外键检查（foreign key check，有没有指向不存在的记录）。
3. 复制备份里还没有的图片，并核对内容。
4. 写说明文件，最后把临时文件改成正式的名字。

所以**有正式名字又有说明文件的，就是做完并检查过的备份**。中途失败时临时文件会删掉；断电或强行结束时可能留下 `.partial` 文件，可以手工删。

### 说明文件

| 字段                       | 内容                                                   |
| -------------------------- | ------------------------------------------------------ |
| `reason`、`issues`         | 为什么备份；相关的 Issue 编号                          |
| `created_at`、`commit`     | 什么时候、用哪个提交的代码做的                         |
| `schema_version`           | 表结构版本                                             |
| `rows`                     | 每张表的记录数，恢复后用来核对                         |
| `size_bytes`、`sha256`     | 备份文件的大小和校验值，变了一个字节就不能恢复         |
| `images`、`images_missing` | 数据库里有几张图片；备份时就找不到的图片（正常是空的） |

## 恢复

1. 在工作台的窗口按 `Ctrl+C` 停掉它；用 DB Browser 之类的程序打开着数据库时也要关掉。
2. 找到要用的备份：

   ```powershell
   uv run python -m agl_workbench.db list
   ```

3. 恢复（换成第 2 步看到的文件名）：

   ```powershell
   uv run python -m agl_workbench.db restore agl-20261225-013045-manual.db
   ```

4. 看输出：`restored:` 是恢复成的备份和记录数，`the database before it:` 是恢复之前自动留的那份。恢复错了，就用同样的命令恢复这一份。

程序做的事：核对备份的校验值和版本 → 复制到数据库旁边再核对一次 → 补上缺少或损坏的图片 → 备份当前的数据库 → 一步替换 → 检查完整性，核对每张表的记录数。最后的检查不通过时，自动换回原来的数据库。

- 当前的数据库**已经损坏**时，它没法正常备份，程序把原来的文件原样放进 `db\before-restore-<时间>\`，不会删；确认不需要后可以手工删掉这个文件夹。
- 恢复到一半断电时，数据库是旧的或新的那一个，不会是半个；可能留下 `db\before-restore-<时间>\` 和 `db\agl.db.restoring`。再恢复一次，确认正常后可以手工删掉。
- 备份的表结构版本比程序旧时照样能恢复，下次启动工作台时自动升级。比程序新时拒绝，要先更新代码。
- 只能恢复备份文件夹里、名字符合规则的文件。换电脑时把整个备份文件夹（连 `images`）复制过去，再把 `AGL_BACKUP_ROOT` 指向它。

恢复练习：备份是否真的能用，恢复过才知道。建议每隔几个月用临时目录试一次，不碰真实数据：

```powershell
$lab = Join-Path $env:TEMP 'agl-restore-drill'
New-Item -ItemType Directory -Force $lab | Out-Null
uv run python -m agl_workbench.db --data-root $lab restore <备份文件名>
uv run python -m agl_workbench.db --data-root $lab status
Remove-Item -Recurse -Force $lab
```

## 谁能写

- **只有工作台写。** 写入在单独的线程 `agl-db` 里排队执行，队列最多 256 条，满了就丢掉新的并计数。磁盘慢、磁盘满、数据库打不开，只会丢数据库的记录，不影响急停、租约、输入和审计日志。
- `restore`、`migrate` 和导入旧录像（`agl_workbench.archive import`，#127）要工作台停着才能运行；`status`、`backup`、`list`、`check` 随时可以。靠 `agl.db.lock` 上的文件锁保证，程序不管怎么退出，锁都会自动放开。
- **不手工改数据库。** 需要纠正数据时，写成脚本或命令，先备份，并在 PR 或 Issue 里记下原因。想看数据可以用 DB Browser for SQLite，以只读方式打开。
- 不存账号邮箱、密钥和令牌。

代码里写入：

```python
def remember_map(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO maps (name, first_seen_at, last_seen_at) VALUES (?, ?, ?)", ...)


workbench.database.submit(remember_map)  # never waits; False when the job was dropped
```

`maps` 由 #92 写（`agl_workbench.db.maps`）：确认在某张地图时加一行或更新 `last_seen_at`，待着不动时每分钟一次。别的表要填 `map_id` 时，在自己的任务里调用 `record_map(conn, 地图名, 等级, 时间)`，它返回编号，没有这一行时先加上。认地图用的参考图不在数据库里，在 `AGL_DATA_ROOT\zones\`，丢了会重新登记（`docs/WORKBENCH.md`“当前地图”）。

一个任务（job）是一个事务（transaction）：全部成功或全部撤销。时间用 `records.utc_text()` 转成文本，图片用 `images.save_image()`。

## 约定

- **时间**：带时区的 ISO 8601 文本，一律用 UTC（Coordinated Universal Time，协调世界时）并精确到毫秒，例如 `2026-12-24T16:30:45.123+00:00`。格式统一，按文字排序就是按时间排序。看的时候换成本机时间：`SELECT datetime(started_at, 'localtime') FROM runs`。
- **STRICT 表**：每列只接受声明的类型，写错类型会报错，不会悄悄存进去。
- **CHECK 约束**：只用在取值不会再增加的列（例如怪物的状态）。SQLite 改 CHECK 要重建整张表，所以会增加的取值（图片的种类、遭遇的结果）由程序检查。
- **不删除，只标记**：重复的怪物标成 `merged` 并指向保留的那个。
- **什么时候加一版**：HP、MP 上限或头像变了，并且稳定读到，才在 `*_versions` 里加一行。例如上限从 2305/351 变成 2307/352，就有两行，能看出是什么时候变的。同一组上限和头像以前有过时，不加行，只更新那一行的时间：玩家的能量上限会来回变。
- **怪物的规则**（什么时候算已确认、怎么算同一种）见 `docs/modules/monster-archive.md`。

## 表和字段

由程序从表结构生成，不要手工改；字段的含义写在 `packages/workbench/src/agl_workbench/db/fields.toml`。

<!-- generated by: uv run python -m agl_workbench.db docs -->
<!-- prettier-ignore-start -->

表结构版本：2。

```mermaid
erDiagram
  characters ||--o{ character_versions : "character_id"
  images |o--o{ character_versions : "portrait_id"
  monsters ||--o{ monster_versions : "monster_id"
  images |o--o{ monster_versions : "portrait_id"
  runs ||--o{ encounters : "run_id"
  maps |o--o{ encounters : "map_id"
  monsters |o--o{ encounters : "monster_id"
  runs ||--o{ observations : "run_id"
  images |o--o{ observations : "image_id"
  monsters |o--o{ observations : "monster_id"
  characters |o--o{ observations : "character_id"
  encounters |o--o{ observations : "encounter_id"
  images |o--o{ observations : "portrait_id"
  monsters |o--o{ monsters : "merged_into"
  images |o--o{ monsters : "name_image_id"
```

### `runs`

工作台每运行一次一行。其他表用运行编号说明“是哪次运行里看到的”。

不能重复：`run_id`。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `run_id` | TEXT | 是 | 运行编号，例如 `20261224-225347-97d6`，和决策记录、画面存档里的相同 |
| `started_at` | TEXT | 是 | 开始时间 |
| `ended_at` | TEXT |  | 正常关闭的时间；空表示还在运行，或者没有正常关闭（崩溃、断电） |
| `commit_sha` | TEXT |  | 运行的代码（`git describe` 的结果），带 `-dirty` 表示有没提交的改动 |
| `tree_version` | INTEGER |  | 状态树的版本 |
| `params_json` | TEXT |  | 这次运行的参数（JSON），现在是规则 agent 的参数，用来比较两次运行 |

### `maps`

见过的地图。

不能重复：`map_id`，`name`。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `map_id` | INTEGER | 是 | 编号 |
| `name` | TEXT | 是 | 地图名，画面上显示的写法 |
| `tier` | INTEGER |  | 地图等级 1–8；读不出来或没有等级时为空 |
| `first_seen_at` | TEXT | 是 | 第一次见到的时间 |
| `last_seen_at` | TEXT | 是 | 最后一次见到的时间 |

### `images`

头像和名称图片。图片本身是文件，这里只记它在哪里；内容相同的只存一份。

不能重复：`image_id`，`sha256`。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `image_id` | INTEGER | 是 | 编号 |
| `sha256` | TEXT | 是 | 图片内容的校验值，也是文件名 |
| `kind` | TEXT | 是 | 图片是什么：`player_portrait`（玩家头像）、`monster_portrait`（怪物头像）、`name`（名称）；由程序检查，以后可以增加 |
| `path` | TEXT | 自动 | 相对于数据库目录的路径，由 `sha256` 自动算出，不用写入 |
| `width` | INTEGER | 是 | 宽，像素 |
| `height` | INTEGER | 是 | 高，像素 |
| `created_at` | TEXT | 是 | 存进来的时间 |

### `characters`

玩家角色，包括自己。

不能重复：`character_id`，`name`。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `character_id` | INTEGER | 是 | 编号 |
| `name` | TEXT | 是 | 角色名，从自己的名牌读出来；还没读到时是“自己” |
| `first_seen_at` | TEXT | 是 | 第一次见到的时间 |
| `last_seen_at` | TEXT | 是 | 最后一次见到的时间 |

### `character_versions`

玩家角色的历次版本：HP 上限、MP 上限或头像变了，并且稳定读到，才加一行；没变时只更新 `last_seen_at`。

不能重复：`version_id`，`character_id` + `first_seen_at`。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `version_id` | INTEGER | 是 | 编号 |
| `character_id` | INTEGER | 是 | 哪个角色（指向 `characters.character_id`） |
| `max_hp` | INTEGER | 是 | HP 上限 |
| `max_mp` | INTEGER | 是 | MP 上限 |
| `portrait_id` | INTEGER |  | 头像（指向 `images.image_id`） |
| `first_seen_at` | TEXT | 是 | 这一版第一次见到的时间，也就是什么时候变的 |
| `last_seen_at` | TEXT | 是 | 这一版最后一次见到的时间 |

### `monster_versions`

怪物的历次版本，规则和 `character_versions` 相同。头像读到以前可以为空，读到后补上，不另加一版。

不能重复：`version_id`，`monster_id` + `first_seen_at`。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `version_id` | INTEGER | 是 | 编号 |
| `monster_id` | INTEGER | 是 | 哪种怪物（指向 `monsters.monster_id`） |
| `max_hp` | INTEGER | 是 | HP 上限 |
| `max_mp` | INTEGER | 是 | MP 上限 |
| `portrait_id` | INTEGER |  | 头像（指向 `images.image_id`） |
| `first_seen_at` | TEXT | 是 | 这一版第一次见到的时间 |
| `last_seen_at` | TEXT | 是 | 这一版最后一次见到的时间 |

### `encounters`

每次遭遇：从目标框出现到消失。

不能重复：`encounter_id`，`run_id` + `first_frame_id`。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `encounter_id` | INTEGER | 是 | 编号 |
| `run_id` | TEXT | 是 | 哪次运行（指向 `runs.run_id`） |
| `map_id` | INTEGER |  | 在哪张地图（指向 `maps.map_id`） |
| `monster_id` | INTEGER |  | 遇到哪种怪物；还没认出来时为空（指向 `monsters.monster_id`） |
| `started_at` | TEXT | 是 | 开始时间 |
| `ended_at` | TEXT |  | 结束时间；空表示还没结束，或者没有正常结束 |
| `outcome` | TEXT |  | 怎么结束的：`defeated`（目标血量读到 0）、`target_gone`（目标框消失，血量没读到 0：打死前的最后一下没拍到、走开、取消选中都可能）、`target_changed`（换了目标）、`cut_off`（没看到结局：录像或运行结束、画面切走） |
| `attacked_us` | INTEGER |  | 它是否攻击了我们：1 是，0 否，空表示不知道。依据是目标框还在时我们掉了血，旁边有别的怪时可能算错 |
| `damage_taken` | INTEGER |  | 我们掉了多少血 |
| `attacks_made` | INTEGER |  | 目标掉了几次血；持续伤害也算，所以不等于按键次数 |
| `first_frame_id` | INTEGER | 是 | 第一帧的编号；和运行编号一起防止同一段录像导入两次 |
| `last_frame_id` | INTEGER |  | 最后一帧的编号 |
| `first_blow` | TEXT |  | 谁先掉血：`target` 是它先打我们（主动攻击），`us` 是我们先打它；空表示没有人掉血、没看到开头，或者分不清先后 |

### `observations`

每次原始读数，全部保留：识别方法改进以后，档案可以从这里重新算出来。当前的 HP 和 MP 一直在变，只记在这里。

不能重复：`observation_id`，`run_id` + `frame_id` + `subject`。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `observation_id` | INTEGER | 是 | 编号 |
| `run_id` | TEXT | 是 | 哪次运行（指向 `runs.run_id`） |
| `frame_id` | INTEGER | 是 | 帧编号，只在一次运行里唯一 |
| `subject` | TEXT | 是 | 读的是谁：`target`（目标框）、`self`（自己的名牌）；同一帧可以各有一行 |
| `seen_at` | TEXT | 是 | 这一帧的时间 |
| `name_raw` | TEXT |  | 读出来的名称原文，不改正 |
| `name_conf` | REAL |  | 名称的置信度，0–1 |
| `tier` | INTEGER |  | 等级 |
| `hp` | INTEGER |  | 当前 HP |
| `max_hp` | INTEGER |  | HP 上限 |
| `mp` | INTEGER |  | 当前 MP |
| `max_mp` | INTEGER |  | MP 上限 |
| `image_id` | INTEGER |  | 名称的图片（指向 `images.image_id`） |
| `monster_id` | INTEGER |  | 认成哪种怪物（指向 `monsters.monster_id`） |
| `character_id` | INTEGER |  | 认成哪个玩家；和 `monster_id` 最多有一个（指向 `characters.character_id`） |
| `encounter_id` | INTEGER |  | 属于哪次遭遇（指向 `encounters.encounter_id`） |
| `reader_version` | TEXT |  | 用哪一版识别程序读的 |
| `portrait_id` | INTEGER |  | 头像的图片；这一帧的头像正在变红时为空（指向 `images.image_id`） |

### `monsters`

怪物和 NPC，由 `agl_workbench.archive` 自动建档（#127）。名称相同、等级不同的算两种。重复建档时标成“已合并”，不删除。

不能重复：`monster_id`，`name` + `tier`。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `monster_id` | INTEGER | 是 | 编号 |
| `name` | TEXT |  | 名称；只在核对通过以后才写，读不准或没有装 OCR 时为空（只有候选可以为空），读出的原文在 `observations.name_raw` |
| `tier` | INTEGER |  | 等级 1–8；罗马数字还不认识时为空（只有候选可以为空） |
| `status` | TEXT | 是 | `candidate`（候选）、`confirmed`（已确认）、`merged`（已合并） |
| `merged_into` | INTEGER |  | 合并到哪一种；只有状态是 `merged` 时才有，也必须有（指向 `monsters.monster_id`） |
| `name_image_id` | INTEGER |  | 名称的图片，用来核对；同一个名称每次的像素都相同，所以名称为空时靠它认出是不是同一种（指向 `images.image_id`） |
| `first_seen_at` | TEXT | 是 | 第一次见到的时间 |
| `last_seen_at` | TEXT | 是 | 最后一次见到的时间 |

<!-- prettier-ignore-end -->
<!-- end of the generated part -->

## 改表结构

表结构由 `packages/workbench/src/agl_workbench/db/migrations/` 里带编号的脚本建立，这种做法叫迁移（migration）。数据库自己记着运行到第几个（`PRAGMA user_version`），启动时只运行后面的。

1. **新增一个脚本** `NNNN_<英文说明>.sql`，编号接着最大的往后排。合并过的脚本不能再改：已经运行过的数据库不会再运行一次，改了就会和新建的库不一样（`test_merged_scripts_are_never_edited` 会拦住）。脚本里不写 `BEGIN`、`COMMIT` 和 `PRAGMA`，程序把每个脚本放在一个事务里运行，失败就整个撤销。
2. **能只加表、加列就只加。** 要删除或改名时分两次：这个版本加上新的并把数据搬过去，下一个版本再删旧的。中间出问题还能退回来。改约束要重建表，照 SQLite 文档的步骤：建新表 → 搬数据 → 删旧表 → 改名（<https://www.sqlite.org/lang_altertable.html#otheralter>）。
3. **写含义**：在 `fields.toml` 里给新的表和列加说明，再运行 `uv run python -m agl_workbench.db docs` 更新本文。
4. **加测试**：
   - 在 `packages/workbench/tests/test_db_schema.py` 的 `MERGED` 里加上新脚本的 SHA-256（测试失败时会显示）；
   - 加一份新版本的样本数据 `packages/workbench/tests/data/db/v<版本>.sql`，每张表至少一行；旧样本不改。测试会从每个旧版本带着数据升级到最新版本。
5. **合并以后**：第一次启动工作台时，自动先做 `-pre-v<新版本>` 备份，再升级。备份做不了就不升级，这次运行不用数据库，总览页会说明。

升级后想退回旧代码：旧程序会拒绝打开新版本的数据库，要恢复升级前的那份 `-pre-v…` 备份，之后写的数据就没有了。

## 常见问题

- **总览页“数据库”写“没有备份位置”**：没有设置 `AGL_BACKUP_ROOT`，或者设置之后没有重启终端和 Claude 桌面应用。
- **“没有备份成功”**：看后面的原因。最常见的是备份盘没接上；接上后运行一次 `backup`，或者重启工作台。
- **“用不了，其他功能照常”**：
  - `is in use`：另一个工作台或 `restore`、`migrate` 正在运行；
  - `has version N, this program knows versions up to M`：数据库比代码新，更新代码（`git pull`），或者恢复升级前的备份；
  - `must be upgraded … needs a backup first`：先设好备份位置；
  - `file is not a database`、`malformed`：文件损坏，用 `restore` 恢复最近的备份。
- **“丢了 N 次写入”**：后面有原因。`database or disk is full` 是磁盘满了，腾出空间后重启工作台；只丢了数据库的记录，审计日志和决策记录另外存放。
- **控制台写 `made a new, empty database` 和 `there was one before`**：数据库文件不见了（误删、换了数据目录），但备份还在。停掉工作台，按提示恢复那份备份。
- **`another program has … open`、`database is locked`**：有别的程序打开着数据库，关掉再试。
- **`restore` 说 `is not the file that was backed up`**：备份文件在备份之后被改过或损坏了，换一份更早的。
