# 模型卡：ppocrv5_mobile_rec（PP-OCRv5 单行文字识别，小模型）

- 清单编号：`ppocrv5_mobile_rec`（`assets/manifest.toml`），文件在 `$AGL_DATA_ROOT/models/ppocrv5_mobile_rec/`：
  - `inference.onnx`：16,534,782 字节，SHA-256 `da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092`（和 Hugging Face 页面公布的一致）
  - `inference.yml`：148,345 字节，SHA-256 `5dfeb2777f6d0db8177d8128a8acfcf6e6276dc4ac73ea3bf0dc06d6a5e85d8e`，里面是字表。类别编号对应哪个字全靠它，所以登记为模型的附带文件（`companions`），和权重一起校验
- 来源：PaddlePaddle 官方的 Hugging Face 组织，[PaddlePaddle/PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx)，版本 `ed152b8b495f84de93cda5709d768548a9127622`，2026-12-25 下载，文件没有改动。
- 用途：读目标名称（#136，`agl_agent.ocr`，ADR 0015）；以后读地图名（#92）。

重新下载：

```powershell
$dir = Join-Path $env:AGL_DATA_ROOT 'models\ppocrv5_mobile_rec'
New-Item -ItemType Directory -Force $dir | Out-Null
$base = 'https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/ed152b8b495f84de93cda5709d768548a9127622'
foreach ($name in 'inference.onnx', 'inference.yml') { Invoke-WebRequest "$base/$name" -OutFile (Join-Path $dir $name) }
uv run python -m agl_contracts.assets verify --id ppocrv5_mobile_rec   # in the repository root
```

## 输入和输出

- 输入：一行文字的 BGR 图片，缩放到 48 像素高，数值换算到 −1 到 1，右边补 0 到至少 320 像素宽。只认单行，不负责找文字在哪里。
- 输出：每个时间步在 18,385 个类别上的概率：第 0 类是空白（CTC blank），接着是字表的 18,383 项，最后是空格。每步取最大的一类，合并重复、去掉空白，就是文字（贪心 CTC 解码）。
- 每个字的置信度是它第一次出现的那一步的概率；整体置信度取最低的那个字（ADR 0015）。

## 训练数据

预训练模型，本项目没有微调。模型页面写明支持简体中文、繁体中文、英文和日文，没有列出训练数据；没有进一步查证。

## 训练配置

由 PaddleOCR 团队训练并导出成 ONNX，本项目没有训练过程。

## 评估结果

在 9 种目标名称（36 个字）上，2026-12-25，onnxruntime 1.32.0，CPU 2 线程：

| 项目                            | 结果                        |
| ------------------------------- | --------------------------- |
| 整名                            | 9/9                         |
| 逐字                            | 36/36                       |
| 裁剪区域移动 2 像素以内，整名   | 225/225                     |
| 每种名称里最低的字置信度        | 0.85（偷猎者）到 1.00       |
| 单次耗时                        | 中位数 18.5 ms，p95 22.1 ms |
| 校验文件加载入                  | 0.4 秒                      |
| 地图名（3 个地图，38 帧，试读） | 38/38                       |

和大模型、Windows 自带 OCR 的对比、样本和做法见 `docs/trials/2026-12-25-name-ocr.md`。复现：

```powershell
uv run --group ocr python -m agl_agent.ocr          # in the repository root
```

## 已知局限

- **样本少，而且参与了选方法**：只有 9 种名称；没有独立测试集。没见过的名称、4 或 5 个字和超过 6 个字的名称、玩家的名字都没有测过。
- **答案没有第二个人复核**：名称由 Claude 看图写下。
- **漏字没有迹象**：漏掉一个字时，剩下的字置信度仍然很高。不能只凭置信度就相信一个名称。
- 会把“采”读成繁体的“採”，把“羚”读成“铃”；都出现在裁剪区域移动或另外的图片处理下，选定的设置没有出现。
- 裁剪区域带上名牌边框时，会把边框读成字。
- 只在 1920×1080 客户区上测过。

## 许可证

- **模型**：Apache-2.0。官方出处：模型页面的 `license: apache-2.0`（[PaddlePaddle/PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx)，发布者是 PaddlePaddle 官方组织）。
- **PaddleOCR 的代码**：Apache-2.0（[LICENSE](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE)）。本仓库没有复制它的代码；前后处理按模型的输入输出格式自己写。
- **运行库**：onnxruntime（MIT）、PyYAML（MIT），以及 onnxruntime 依赖的 flatbuffers（Apache-2.0）、protobuf（BSD-3-Clause）。只在可选依赖组 `ocr` 里。
- **对本项目的影响**：Apache-2.0 允许使用、修改和再分发，再分发时要附上许可证和版权声明。权重只放在本机，不进仓库（ADR 0006），目前没有再分发。这不是法律意见。
