# ADR 0009：Python 用 3.14；GPU 推理用 PyTorch 官方源的 CUDA 13 构建（cu132）和 PyPI 上的 onnxruntime-gpu（CUDA 13）；解释器由 uv 管理并放在 AppData 之外

- 状态：已接受
- 日期：2026-12-10
- 修订：2026-12-18，Issue #9，升级 Python 时改为直接修订本 ADR
- 修订：2026-12-25，Issue #136，第 3 条加上文字识别的例外（ADR 0015）
- 关联：Issue #3

## 背景

- ADR 索引把“Python 版本和 GPU 推理环境”列为尚未决定，规则是：选关键依赖都有 Windows 安装包的最新版本。
- 关键依赖：PyTorch（CUDA 构建）、ONNX Runtime 的 GPU 版、OpenCV，以及截屏库（ADR 0005 待比较的 DXcam 和 WGC，另加 mss 作为对照）。
- 本机 GPU 是 RTX 5060 Ti（Blackwell 架构，计算能力 12.0，16 GB 显存），驱动 610.88，驱动支持的 CUDA 最高到 13.3。本机没有安装 CUDA Toolkit。
- 旧项目要求 Python 3.11 以上，它的两个虚拟环境都已损坏（基础解释器不存在）。
- Claude 桌面应用是 MSIX 应用：从它启动的命令在 `AppData` 下新建的文件夹会被重定向到应用私有目录。uv 默认把解释器装在 `AppData\Roaming\uv\python`，这样建出的 `.venv` 在用户自己的终端里找不到基础解释器。

### 实测（2026-12-10，Issue #3）

在 `$env:CLAUDE_LAB_DIR\sandbox` 下，用 uv 为每个候选版本新建虚拟环境，从 `https://download.pytorch.org/whl/cu132` 和 PyPI 安装依赖，运行同一个探测脚本：一个小卷积网络先在 PyTorch 的 GPU 上推理，再导出成 ONNX，用 ONNX Runtime 的 CUDA 执行提供程序推理。

各包 Windows 安装包覆盖的 Python 版本（2026-12-10 查询 PyPI 和 PyTorch 官方源）：

| 包                      | 最新版   | Windows 安装包                           |
| ----------------------- | -------- | ---------------------------------------- |
| torch（cu132 源）       | 2.15.0   | cp311–cp315                              |
| torch（cu130 源）       | 2.14.1   | cp310–cp315                              |
| torch（cu128 源）       | 2.11.0   | cp310–cp314（最新只到 2.11.0）           |
| torch（PyPI）           | 2.15.0   | cp311–cp315，约 120 MiB，只有 CPU 构建   |
| onnxruntime-gpu（PyPI） | 1.32.0   | cp311–**cp314**，CUDA 13.0、cuDNN 9 构建 |
| numpy                   | 2.5.5    | cp312–cp315                              |
| dxcam                   | 0.3.0    | cp310–**cp314**                          |
| opencv-python           | 5.1.0.95 | abi3（不限版本）                         |
| windows-capture         | 2.0.1    | abi3（不限版本）                         |
| mss                     | 10.2.0   | 纯 Python                                |

3.15 被 onnxruntime-gpu 和 dxcam 挡住，所以实测 3.14，并用 3.13 对照：

| 项目                                  | Python 3.14.10                        | Python 3.13.12 |
| ------------------------------------- | ------------------------------------- | -------------- |
| 安装（torch 2.15.0+cu132 等 22 个包） | 成功                                  | 成功           |
| `torch.version.cuda`                  | 13.2                                  | 13.2           |
| `torch.cuda.is_available()`           | True                                  | True           |
| 设备、计算能力                        | RTX 5060 Ti，12.0                     | 同左           |
| `torch.cuda.get_arch_list()`          | sm_75、80、86、90、100、**120**       | 同左           |
| PyTorch 推理（批量 8，640×640，每批） | 4.97 ms                               | 4.99 ms        |
| ONNX Runtime 会话的执行提供程序       | CUDAExecutionProvider、CPU            | 同左           |
| ONNX Runtime 推理（640×640，每次）    | 1.82 ms                               | 1.91 ms        |
| OpenCV                                | 5.1.0 可导入（PyPI 版不带 CUDA 模块） | 同左           |
| dxcam、windows_capture、mss           | 都能导入                              | 同左           |

- ONNX Runtime 的 CUDA 库来源：先导入 torch 时，它直接用 torch 自带的 CUDA 13 和 cuDNN 9 动态库（`torch\lib` 里的 `cudart64_13.dll`、`cudnn64_9.dll`）。不导入 torch、只调用 `onnxruntime.preload_dlls()` 时，它也会先去找同一个 CUDA 大版本的 torch 的 `lib` 目录，会话同样拿到 CUDA 执行提供程序。所以不需要安装 CUDA Toolkit，前提是 torch 和 onnxruntime-gpu 的 CUDA 大版本相同。
- 截屏库只验证了能导入，没有实际截屏；截屏后端的比较属于 ADR 0005 的基准测试。
- “RTX 50 系列需要 CUDA 12.8 以上构建”这一点只验证了一半：cu132 构建的架构列表里有 sm_120，能跑；没有实测更旧的构建（例如 cu126）确实不能跑。

## 决定

1. **Python 3.14**。仓库根目录的 `.python-version` 写 `3.14`，所有包的 `requires-python` 写 `>=3.14,<3.15`。这是应用，不是供别人安装的库，所以设上限：GPU 相关的安装包总是晚于新的 Python 版本出现，上限让 uv 只为 3.14 解析锁文件。升级 Python 时同时改两个界限，并按 ADR 索引的修改规则更新本 ADR，附实测。
2. **PyTorch 用官方源的 CUDA 13 构建**，当前为 `cu132`（torch 2.15.0+cu132）。PyPI 上的 Windows 版只有 CPU 构建，不能用。等第一个用到 torch 的 Issue 再把它加进工作区：在 `pyproject.toml` 里声明一个 `explicit = true` 的 uv 源（index），只让 torch 系列从这个源安装，其他包仍从 PyPI 安装。
3. **ONNX Runtime 用 PyPI 上的 `onnxruntime-gpu`**（1.32.0，CUDA 13.0 构建），和 torch 装在同一个环境里，共用 torch 带的 CUDA 和 cuDNN 动态库。两者的 CUDA 大版本必须一致；升级其中一个时，用本 ADR 的探测方法重新确认会话拿到 `CUDAExecutionProvider`。例外：文字识别用 CPU 版 `onnxruntime`，放在依赖组 `ocr` 里（ADR 0015）；两个包提供同名的模块，不能装在同一个环境里。
4. **OpenCV 用 PyPI 上的 `opencv-python`**，不带 CUDA 模块：GPU 计算交给 PyTorch 和 ONNX Runtime，OpenCV 只做 CPU 上的图像处理。
5. **不安装系统级 CUDA Toolkit**，GPU 依赖全部来自 Python 安装包。驱动保持在支持 CUDA 13.x 的版本。
6. **解释器由 uv 管理，放在 AppData 之外**：用户环境变量 `UV_PYTHON_INSTALL_DIR` 指向 `AppData` 以外的目录（和 `UV_CACHE_DIR` 放在同一个盘）。这个变量属于机器配置，记录在 dotfiles 里，不放进本仓库。
7. 本 ADR 只定环境。工作区的结构、检查命令和依赖方向检查见 Issue #3 的 PR：导入名为 `agl_contracts`、`agl_io`、`agl_agent`、`agl_workbench`，类型检查用 pyright 的 strict 模式，依赖方向由 import-linter 检查。

## 备选方案

| 方案                                       | 优点                                              | 缺点                                                                                                 | 为什么没选                                         |
| ------------------------------------------ | ------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| Python 3.15                                | 最新                                              | onnxruntime-gpu 和 dxcam 还没有 3.15 的 Windows 安装包                                               | 关键依赖装不上                                     |
| Python 3.13                                | 生态更成熟，各种包的支持时间更长                  | 实测和 3.14 没有差别                                                                                 | 规则是选关键依赖都支持的最新版本                   |
| PyTorch cu128 构建                         | 第一个支持 Blackwell 的 CUDA 版本                 | 官方源最新只到 torch 2.11.0（2026-12-10 查询），和 PyPI 上 CUDA 13 构建的 onnxruntime-gpu 大版本不同 | torch 版本落后，也无法和 ONNX Runtime 共用 CUDA 库 |
| 安装系统级 CUDA Toolkit，让各个库共用      | 不依赖 torch 带的动态库                           | 多一个要手动安装和升级的系统组件，版本要和每个库对齐                                                 | Python 安装包已经自带所需的库                      |
| PyPI 上的 torch（CPU 构建）加 ONNX Runtime | 安装包小（约 120 MiB，CUDA 构建解压后约 2.8 GiB） | 训练和 PyTorch 推理只能用 CPU；ONNX Runtime 也找不到 CUDA 库                                         | 检测模型的训练和对比需要 GPU                       |
| 用系统 Python 或 winget 安装的 Python      | 不需要 uv 下载解释器                              | 全局规则规定 Python 只用 uv 管理                                                                     | 与本机环境规则冲突                                 |

## 后果

- 好处：
  - Python 和 GPU 环境有一个明确的、经过实测的组合，后续 Issue 不用再各自试。
  - 不需要 CUDA Toolkit，换机器时只要驱动足够新，`uv sync` 就能装出能用的 GPU 环境。
  - torch 和 ONNX Runtime 共用一套 CUDA 库，不会在同一个进程里加载两个 CUDA 版本。
- 代价和风险：
  - CUDA 构建的 torch 很大（`torch\lib` 实测 2861 MiB，约 2.8 GiB）。每个工作树各有一个 `.venv`，uv 的缓存用硬链接时不重复占用，跨盘时会复制。
  - torch 来自 PyTorch 官方源，dependabot 的 uv 生态可能看不到它的新版本，升级要手动进行。
  - ONNX Runtime 依赖 torch 的 `lib` 目录。只装 ONNX Runtime、不装 torch 的环境，要改装 `onnxruntime-gpu[cuda,cudnn]`（从 PyPI 装 NVIDIA 的动态库）。
  - 本次只测了推理，没有测训练、TensorRT 执行提供程序和 Ultralytics。
- 以后什么情况下应该重新考虑：
  - onnxruntime-gpu 和 dxcam（或 ADR 0005 选定的截屏后端）都有了 3.15 的 Windows 安装包。
  - onnxruntime-gpu 换到和 torch 不同的 CUDA 大版本。
  - 需要 TensorRT 或 OpenCV 的 CUDA 模块。
