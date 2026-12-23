# io（`agl_io`）

游戏窗口、截屏和输入：agent 和工作台的“眼”和“手”的底层。依赖 `contracts`。

## 窗口和截屏（#5，ADR 0010）

- `agl_io.window`：游戏窗口探测。
- `agl_io.capture`：帧来源接口，只留最新帧；默认 WGC，备用 DXcam。
- 基准测试：`uv run python -m agl_io`。
- 测试用的假对象在 `agl_io.testing`。

## 安全输入库（#6，ADR 0004）

`agl_io.input` 是 agent 和工作台共用的输入库，游戏输入只经过 `InputController`。它强制执行急停、人类输入时暂停、输入租约、前台和客户区检查、频率上限、带帧引用的检查，并写只追加的审计日志。

- **切到前台**（#39）：`InputController.focus_game` 要租约，先 `SetForegroundWindow`，不行再用 `AttachThreadInput` 试一次，审计类型 `focus`。工作台的 `act`、`act_sequence` 遇到游戏在后台时先自动切一次，切不过去时响提示音，另有 MCP 工具 `focus_game`（`docs/WORKBENCH.md`）。
- **整台机器一个控制器**（#29，ADR 0013）：`start()` 先取得 `InputOwnership`（真实实现是 `agl_io.input.win32.Win32InputOwnership`：命名互斥量 `Global\agl-input-controller` 加 `AGL_DATA_ROOT/input-owner.json`），拿不到就抛 `InputOwnedError`（写明持有者）。上一个持有者没有正常释放时，对 `InputSystem.pressed()` 报告的按键各发一次松开，审计 `release`、`previous_owner_crashed`。每条审计记录带 `pid`。假对象：`agl_io.testing.FakeMachine`、`FakeOwnership`（`die()` 模拟进程被强杀）。
- **急停的来源和经同意解除**（#101）：每次急停记下来源（`ControllerStatus.stop_cause`，例如 `system/startup`、`claude/requested`、`user/hotkey`）。物理 `Pause` 解除任何急停；`InputController.clear_with_consent(consent, reason)` 只解除来源在 `CONSENT_CLEARABLE` 上的急停（启动时的急停、Claude 的 `emergency_stop`），要求同意原文、按键监视在运行、3 秒没有人类输入（`SafetyConfig.consent_quiet_s`），不要求游戏在前台；先写审计记录再解除，拒绝也写记录。已急停时又来一个不在白名单上的急停，就只能用物理键解除。工作台的入口是命令 `agl_workbench.clear_stop`（`docs/WORKBENCH.md`“急停”，ADR 0004 第 5 条）。
- 审计记录的版本见 `docs/modules/contracts.md`。
