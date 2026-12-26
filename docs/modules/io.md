# io（`agl_io`）

游戏窗口、截屏和输入：agent 和工作台的“眼”和“手”的底层。依赖 `contracts`。

## 窗口和截屏（#5，ADR 0010）

- `agl_io.window`：游戏窗口探测。
- `agl_io.capture`：帧来源接口，只留最新帧；默认 WGC，备用 DXcam。
- 基准测试：`uv run python -m agl_io`。
- 测试用的假对象在 `agl_io.testing`。

## 鼠标指针（#201，ADR 0001 第 1 条）

`agl_io.pointer.read_pointer()` 返回屏幕上鼠标指针当前的图案（64×64，BGR，黑底，指针在左上角）；没有指针或读不到时返回 `None`。图案固定是缩放 100% 时的大小：主显示器放大时，Windows 会给工作台这种自己处理缩放的进程更大的指针，所以读的时候临时关掉当前线程的缩放感知，读完恢复。只读，不发输入，一次不到 0.2 毫秒。截屏默认不含指针（ADR 0010），所以单独向 Windows 读。图案是什么意思由调用方判断（`agl_agent.policy.pointer`）。

## 安全输入库（#6，ADR 0004）

`agl_io.input` 是 agent 和工作台共用的输入库，游戏输入只经过 `InputController`。它强制执行急停、人类输入时暂停、输入租约、前台和客户区检查、频率上限、带帧引用的检查，并写只追加的审计日志。

- **切到前台**（#39）：`InputController.focus_game` 要租约，先 `SetForegroundWindow`，不行再用 `AttachThreadInput` 试一次，审计类型 `focus`。工作台的 `act`、`act_sequence` 遇到游戏在后台时先自动切一次，切不过去时响提示音，另有 MCP 工具 `focus_game`（`docs/WORKBENCH.md`）。
- **整台机器一个控制器**（#29，ADR 0013）：`start()` 先取得 `InputOwnership`（真实实现是 `agl_io.input.win32.Win32InputOwnership`：命名互斥量 `Global\agl-input-controller` 加 `AGL_DATA_ROOT/input-owner.json`），拿不到就抛 `InputOwnedError`（写明持有者）。上一个持有者没有正常释放时，对 `InputSystem.pressed()` 报告的按键各发一次松开，审计 `release`、`previous_owner_crashed`。每条审计记录带 `pid`。假对象：`agl_io.testing.FakeMachine`、`FakeOwnership`（`die()` 模拟进程被强杀）。
- **急停的来源和经同意解除**（#101）：每次急停记下来源（`ControllerStatus.stop_cause`，例如 `system/startup`、`claude/requested`、`user/hotkey`）。物理 `Pause` 解除任何急停；`InputController.clear_with_consent(consent, reason)` 只解除来源在 `CONSENT_CLEARABLE` 上的急停（启动时的急停、Claude 的 `emergency_stop`），要求同意原文、按键监视在运行、3 秒没有人类输入（`SafetyConfig.consent_quiet_s`），不要求游戏在前台；先写审计记录再解除，拒绝也写记录。已急停时又来一个不在白名单上的急停，就只能用物理键解除。工作台的入口是命令 `agl_workbench.clear_stop`（`docs/WORKBENCH.md`“急停”，ADR 0004 第 5 条）。
- **松开失败时补发**（#165，ADR 0004 第 5 条）：
  - 规则：没发出去的“松开”留在 `_pending` 里，看门狗每 `SafetyConfig.release_retry_s`（0.25 秒）补发，只补还没松开的（`InputSendError.sent` 之后的）。期间 `ControllerStatus.pending_release` 写明是哪些键、原因和错误，`held_keys`、`held_buttons` 也算上它们；`acquire_lease`、`execute`、`focus_game` 以 `release_pending` 拒绝。满 `release_timeout_s`（10 秒）触发急停 `system/release_failed`，每次卡住只触发一次，所以用户按 `Pause` 解除后不会马上又停，但键松开之前仍然不收输入。
  - 用户接手：按键监视把人类输入是哪个键（`RawKey`、`RawButton`）告诉控制器，用户自己按下或松开了清单上的键，就划掉它（`user_took_over`）。程序注入的按键不算。
  - 不用 `GetAsyncKeyState` 判断键是不是已经松开：安全桌面（用户账户控制、锁屏）在前面时，它对所有键都返回 0，会误以为已经松开。多发一次“松开”没有坏处。
  - 没发出去的“按下”不算按住，也就不会补发它的“松开”：那个键可能是用户按着的。
  - 审计（`release`）：第一次失败记 `failed`，原因是当初为什么要松开；补发成功记 `released`、`release_retried`；中间的失败不逐条记，免得锁屏几小时写满日志。#165 之前的失败记成 `released`，`detail` 里有 `failed to release`，照样能读。
  - 关闭：`close()` 最多再试 1 秒，仍失败就记 `failed`、`closed`，并以 `InputOwnership.release(clean=False)` 交还，留下标记文件，下一个控制器启动时按“上一个持有者崩溃”清理。启动时的清理发送失败也同样补发。
  - 已知限制：启动时如果安全桌面正在前面，`InputSystem.pressed()` 读不到按着的键，这次清理会以为没有键卡住。用户在安全桌面上按的键，按键监视也看不到。
- 审计记录的版本见 `docs/modules/contracts.md`。
