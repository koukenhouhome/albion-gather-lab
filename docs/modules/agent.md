# agent（`agl_agent`）

画面状态树、节点检测、评测，以及规则 agent。依赖 `io` 和 `contracts`；工作台只导入公开接口：`agl_agent.state`、规则 agent `agl_agent.policy` 和节点检测器，不导入评测工具（ADR 0012 第 9 条，#89 修订）。

## 分层状态树（#44、#45，ADR 0012）

`agl_agent.state` 是分层状态树：

- **窗口层**：进程和窗口探测。
- **客户端层和游戏内层**（#45）：`agl_agent.state.screen`，按固定区域的界面颜色和参考图相似度判定，状态树版本 9。
  - #60：用 N 键区域地图右侧固定按钮竖条的模板相似度判定 N 地图（参考图 `region_map_buttons.png` 在包里）；提高了选角色栏位的阈值；目标名牌只在玩家名牌亮着时读。
  - #69：用读条左侧图标和锡矿参考图 `gather_icon_tin.png` 的模板相似度区分采集读条；其他读条（召唤坐骑、站起来、技能）判新状态 `channeling`。
  - #126：目标名牌除了米色占比 ≥ 0.5，还要求名牌下沿和参考图 `target_plate_edge.png` 的相似度 ≥ 0.7，否则 `target_name_plate` 记为 0。原因是阳光照亮的沙地和名牌颜色接近。比对的窄带在名字下方、血条填充上方，名字长短和血量都不影响它。
- 真实画面回归测试读本机的调整集 `state_obs_tune_v5`，没有数据时跳过。
- **区域只定义一次**（#80）：每个 `Feature`（`agl_agent.state.feature`）用 `rects` 声明自己的区域，`measure` 只把裁下来的区域交给读数函数，读不到别处；`gate` 是先要看的另一个要素（例如目标名牌只在玩家名牌亮着时读），`regions` 是两者的全部区域。`Element.features` 把它们公开给工作台的 `/live`。状态树的结果没有变，版本不升。
- 在存盘的图片上重跑状态树：`agl_agent.state` 的 `load_frame`（PNG 或 JPEG 读成一帧）和 `classify_frame`（当作窗口可见、在前台来判断）。评测、`node_done` 观测和工作台的帧详情页共用这一份（#78 时从 `state_eval.classify` 移过来，因为工作台只能导入 `agl_agent.state`）。

## 按状态的评测（#46，完成条件 3）

`uv run python -m agl_agent.state_eval` 用资产清单里用途为 `holdout_test` 的测试集（默认 `state_obs_holdout_v1`）和各自的 `labels.csv`，按状态报告样本数、会话数、访问数、准确率（“未知”算错）和 Wilson 区间。退出码 0 全部达标、1 有状态未达标、2 无法运行。

- `state_obs_holdout_v2`、`state_obs_holdout_v3`、`state_obs_holdout_v4` 各评测过一次后不再是测试集（#60）。
- 测试集不能用来调检测要素。结果见 `docs/trials/2026-12-20-state-holdout-v2.md` 和 `docs/trials/2026-12-22-state-holdout-v3.md`。

## V2 锡矿检测模型

- **基线评估**（#33）：`agl_agent.baseline_eval`。`uv run --group detect python -m agl_agent.baseline_eval` 在 0.01 的容差内重现旧验证集指标，固定阈值审计完全一致；加 `--dataset tin_ore_holdout_v2` 在锡矿独立测试集上评估（#64，只接受用途为 `holdout_test` 的数据集，标注规则和逐帧来源见 `docs/datasets/tin_ore_holdout_v2.md`）。两份结果都在模型卡 `docs/models/tin_ore_v2.md`。
- **实时节点检测**（#87）：`agl_agent.nodes` 有检测器接口 `NodeDetector`、实时路径 `observe_frame`（BGRA 帧 → 节点观测，默认置信度 ≥ 0.25 两类都输出）、V2 的 Ultralytics 实现（只在 `detect` 组可用）和假检测器 `agl_agent.nodes.testing`。`uv run --group detect python -m agl_agent.nodes` 在锡矿独立测试集上对比实时路径和 `baseline_eval`，并实测单帧耗时。输出的契约见 `docs/modules/contracts.md`。工作台托管的规则 agent 用它（#89）。Ultralytics 只在 `agl_agent.nodes.yolo` 里导入（#89 从 `baseline_eval.runner` 挪过来，工作台因此不必导入评测工具）。

## 跨帧判定“节点采完”（#88，完成条件 3）

- `agl_agent.node_done` 的 `NodeDoneTracker` 跟一个节点，从点击开始逐帧吃状态快照和节点观测：看到 `gathering`、回到 `operable`、被采的节点持续 ≥ 0.5 秒且 ≥ 2 帧不见了，发出 `NodeDone`（依据帧、置信度）；还活着时发 `RoundEnded`。不读节点面板。事件类型只在 `agl_agent` 内部，落盘由 #89 写成 `DecisionRecord(node_done)`。
- 怎样算“不见了”（#106，两个节点挨着时不漏判）：
  - 角色附近（客户区约 (960, 470)，半径 180 px）没有活节点；或者
  - 读条消失前最后一帧里，附近的活节点有一个不在原位了（框中心相差超过 25 px），而剩下的活节点都还在原来有节点的位置。不判断采的是哪一个：读条消失时只有被采的那个会变，锁“离角色最近的”在邻居更近时会锁错。
  - 附近的活节点都还在，但出现了一个采集期间没见过的残桩：被采的节点原先看不见（被坐骑、名牌、鼠标提示框挡住），算采完。没有新残桩时只按第一条判断。
  - 画面移动了（角色走开）：对每种可能的平移量，数有多少已知节点平移后还能对上，取对上最多的；不超过 500 px/秒。再到平移后的位置看原来附近的活节点：都还活着就没采完，走多远都不报；有一个变成残桩就算采完。被采的节点原先就看不见，或者平移后的位置上什么都没检测到（可能走出了画面），不下结论。
  - 局限：被采的节点被完全挡住、附近没有别的活节点、状态树又漏看读条时，会误报采完（#106 之前也一样）。
  - 局限：被采的节点看不见、残桩也没认出来、旁边有活节点时会漏判；采集期间一直没露出来的旧残桩突然露出来时会误报。数字见数据卡。
- 评测命令 `uv run --group detect python -m agl_agent.node_done --dataset <编号>`，对独立测试集拒绝参数覆盖，没有默认数据集。成绩：#88 的判定在 `node_done_holdout_v1` 上 23/24 = 95.8%；#106 第一版在 `node_done_holdout_v2` 上 19/21 = 90.5%，**没有达到** 95%；之后加了新残桩和画面平移两条规则，在新录的 `node_done_holdout_v3` 上 27/27 = 100%，没有误报，**达到** 95%。v1、v2、v3 都不要再跑。状态树和检测结果缓存在 `AGL_DATA_ROOT/cache/node_done/`。片段集的布局、标注规则、判对规则和调参结果见 `docs/datasets/node_done.md`。
- 真实数据回归测试 `test_node_done_real.py` 读两份调整集和缓存（另有一组在被采的节点旁边加人造的活节点），没有本机数据时跳过。

## 过渡看门狗（#66，v0.2 完成条件 2）

`agl_agent.watchdog` 的 `TransitionWatchdog` 计算画面停在过渡里多久。以下情况都算过渡：任何一层判成“未知”、客户端层是 `loading`、窗口层没有画面、没有新帧。

- 连续超过 30 秒（`DEFAULT_TIMEOUT_S`，参数可调；#66 定的是 15 秒，#89 决定 1 改为 30 秒）就返回一次超时。依据：自己恢复的断线最长约 20 秒（`recordings/i88/s18-05`），正常过图的淡出不超过 5.5 秒，30 秒是 20 秒的 1.5 倍；真掉线会落到登录画面，主循环看到就立即交还，不靠计时（`docs/game/client.md`）。
- 超时能生成决策方为 `agent` 的 `hand_back` 决策记录。触发一次后，要等画面在新的一帧上恢复成确定状态才会再次触发。
- 时间由调用方传入（单调时钟）：每个新快照调用 `observe`，每轮调用 `check`。规则 agent 的状态机每一步都调用它（#89）。
- `test_watchdog_real.py` 用 `s6-06` 回放，本机没有录像时跳过：30 秒时重连和黑屏都不触发；按 15 秒验证机制时只有黑屏触发；状态机把两段过渡都等过去，掉回登录画面时交还（`dropped_to_login`）。

## 读画面上的文字（#136，ADR 0015）

`agl_agent.ocr` 把一张只有一行文字的小图读成文字，现在用于目标名称，以后 #92 用它读地图名。工作台还没有接入，接入和建档在 #127。

- **接口** `TextRecognizer`：输入 BGR 小图，输出 `RecognizedText`：文字、整体置信度（最不确定的那个字）、每个字的置信度、模型编号和权重版本。
- **`ppocr`**：PP-OCRv5 小模型的实现，需要可选依赖组 `ocr`。`load_recognizer(data_root)` 先按资产清单校验权重和字表，再载入（约 0.4 秒）。没装依赖组或文件不对时，抛出的错误里写明怎么解决。
- **`TextReader`**：什么时候识别。每帧调用 `read(图片)`，立即返回：
  - 见过的图片（每个像素相差不超过 40）从内存回答，约 3 微秒；和 64 张都对不上时约 0.2 毫秒。
  - 没见过的交给单独的线程，这次返回 `None`，之后的调用拿到结果。只排最新的一张，旧的丢掉。
  - `remember(图片, 文字)` 预先教它已知的名称图片，#127 从数据库里读出来放进去，这样认识的怪不用识别。
  - 载入失败后不再重试，`error` 说明原因，`read` 只用记住的图片回答；某张图片识别出错时也不重复试。
- **`name_plate`**：目标名称的裁剪区域 `TARGET_NAME_RECT`（客户区 (340, 22, 108, 18)，只取名牌内部）和图片处理（灰度）。它不判断有没有目标，调用方先看状态树是不是 `engaged`。
- **不参与安全判断**：`agl_agent.state` 不能导入 `agl_agent.ocr`（import-linter 检查）。
- 评测命令 `uv run --group ocr python -m agl_agent.ocr`，用数据集 `target_names_v1`：9 种名称全部读对，单次约 19 ms。退出码 0 全部读对、1 有读错、2 不能运行。对比和局限见 `docs/trials/2026-12-25-name-ocr.md`、`docs/models/ppocrv5_mobile_rec.md`。
- 名牌不透明：同一个名称每帧的像素都相同，多读几帧不增加证据；漏字也不会降低置信度。使用结果时要和 HP/MP 上限等其他信息核对。
- 测试：`test_ocr.py`、`test_ocr_reader.py` 用假的识别器（`agl_agent.ocr.testing`）和假的模型会话，CI 里运行；`test_ocr_real.py` 用真模型，没有数据或依赖组时跳过。

## `detect` 依赖组（#54，ADR 0009）

Ultralytics（AGPL-3.0，精确固定版本，Dependabot 忽略）和 torch cu132 只在可选依赖组 `detect` 里，CI 和 `uv sync` 不装（`uv sync` 还会把它卸掉，再用 `--group detect` 时重新安装）。只有 `agl_agent.baseline_eval.runner` 在运行时导入 Ultralytics（`agl_agent.nodes.ultralytics_detector` 通过它拿模型）。

## 规则 agent（#89，v0.2）

`agl_agent.policy` 是不依赖 Claude 的采集 agent：显式状态机（#89 方案 A，ADR 0001 第 3 条），作为工作台的托管任务运行（ADR 0013，工作台一侧见 `docs/WORKBENCH.md`“规则 agent”）。

- **`machine`**：`GatherMachine` 是纯逻辑，每一步吃一个状态快照、同一帧的节点观测和画面平移量，输出决定：`Click`（发输入）或 `Note`（`wait`、`node_done`、`give_up`、`hand_back`），理由以规则名开头（`Rule`）。只在改变做法时出决定，不是每帧一条。
  - 主线：找矿（点最近的、可点的活矿）→ 走近 → 采集中 → `NodeDone` 判采完（`agl_agent.node_done`）→ 找下一个。一轮结束但节点还活着时，先等 1 秒看游戏是否自己继续，再点一次；读条消失 3 秒还没有结论时，直接找下一个活矿（#106）。
  - 没有可点的活矿：连续约 3 秒且至少 3 帧（参数）后，先挪一步（`step_aside`，约 150 px）再看同样久，露出可点的矿就继续采，否则 `hand_back`（`no_nodes_in_view`）并结束（#113）。这一步是为了排除“矿被角色头顶的名牌挡住”：在下、左下、右下、左、右里选最像脚下地面的，不往上走；每次交还前只挪一次，点过新的矿以后才能再挪；被输入层拒绝的不算挪过。除此以外不走动探索（#89 决定 3）。
  - 卡住（标准 6）：点击后 1.5 秒画面没有平移、目标还没到手边、没有采集读条。目标在手边（≤ 140 px）时等 4 秒。平移量未知的帧算“在走”。
  - 绕行和放弃（标准 7）：卡住后先点“角色到目标”连线中点向一侧偏 150 px 的点，停下后再点目标；不行再试另一侧；都不行就 `give_up`（`detour_failed`）。先试哪一侧（#113），依次看：① 这次运行里在附近（150 px）卡住过，先试当时走通的一侧（按绕行点的世界位置记，不按“左右”记，从对面过来也认得出）；② 两个绕行点哪个更像角色刚走过来的地面，相差超过 0.05 才算；③ 否则先左后右。只决定先后，每侧仍然最多试一次；理由里写出两侧的相似度。点击后 15 秒还没开始采集也放弃（`gather_never_started`）。连续放弃 3 个就 `hand_back`。
  - 任何模式下先检查：看门狗（30 秒）→ 登录或选角色画面（立即交还）→ 过渡（“未知”、加载、没画面：不发输入、只记一次 `wait`）→ `engaged`、`occluded`（交还）→ `channeling`（等待，最多 30 秒）。
  - 找矿时游戏已经在采集（断线等待之后，或游戏自己继续采）：直接进入“采集中”跟着判采完，不再点。
  - 输入层连续拒绝 3 次点击（游戏在后台切不过来、画面变了等）：`hand_back`（`input_refused`），不无限重试。
  - 等待只覆盖还有新帧的过渡（重连遮罩、加载、黑屏）。agent 持有租约时，工作台的守卫超过约 1 秒没看到新帧就收回租约（`guard_blind`，失败即关闭，ADR 0012 第 3 条），所以窗口最小化或截屏卡住时 agent 会交还，不会等满 30 秒（#89 审查后决定保留守卫的这条）。
- **`motion`**：`PanEstimator` 用相邻两帧画面四块地面区域（缩小 4 倍）的相位相关估计平移量，取一致的几块的中位数；`Odometer` 把平移量累加成角色的世界位置（世界像素：相对起点的客户区像素，#89 决定 2）。在 `recordings/i88/s19-03` 上，点击后的走动累计约 133 px，停在石头边后每帧平移量小于 0.3 px。
- **`ground`**（#113）：一个位置有多像地面。取 80×80 px 的 CIELAB 色度直方图，和同一帧里的参考地面比（1 减 Bhattacharyya 距离，3 块参考取中位数）。绕行时的参考在角色身后，不在脚边：卡住时脚边常常就是障碍物。状态机不碰像素：`ground_query` 说要比哪些位置，`loop` 量好后放进这一步的 `Sight.ground`；每次约 0.4 毫秒。标注过的 49 种情况里，先试的一侧是地面的有 42 次（固定先左是 23 次），见 `docs/trials/2026-12-25-ground-likeness.md`。
- **`blacklist`**：放弃的目标按世界位置拉黑 5 分钟，半径 60 px（标准 8）。
- **`loop`**：`GatherAgent` 每 0.25 秒看一次最新帧，新帧才跑检测器和平移估计，只处理最新一帧；输入、记录和等待都通过工作台给的 `AgentIO`。
- 参数（`GatherParams`）是根据 #88 录像的第一版猜测；#91 的验收演示用默认值一次通过，没有调整（`docs/trials/2026-12-25-v02-demo.md`）。
- 已知局限：
  - 被角色名牌挡住的矿置信度低于 0.5，不会被选中（2026-12-24 实测，`docs/game/gathering.md`）。交还前挪一步应该能让它露出来（#113），还没有在游戏里测过（#142）。真的没有矿时，交还因此晚约 3 秒。
  - 绕行点只按几何位置取，画面内容只决定先试哪一侧。两侧都是障碍时照样会点上去，动物尸体和怪也没有单独识别，仍可能误点。
  - 相似度只看颜色：地面有阴影分界、障碍和地面颜色接近（干灌木、夜里的岩石）时会选错或分不出，这时最多多花一次绕行。
- 测试：`test_policy.py` 用假快照和假节点观测覆盖每个转移；`test_policy_real.py` 用 `s19-03` 验证卡住判定：点击后 3.2 秒判卡住，走动期间不误判，先绕右侧；`test_ground_real.py` 用真的卡住过的画面和标注过的 19 帧验证先试哪一侧，并固定选对、选错的次数（#113）。后两个在本机没有录像时跳过。
- 回放（#90，v0.2 完成条件 4）：`agl_workbench.replay` 把 Claude 的决策记录喂给 `GatherMachine`，比较决定的种类和目标，见 `docs/WORKBENCH.md`“回放”。改了选矿或判采完的规则后，出现新的不一致时测试会失败。
