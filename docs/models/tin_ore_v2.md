# 模型卡：tin_ore_v2（T3 锡矿检测 V2）

- 清单编号：`tin_ore_v2`（`assets/manifest.toml`），文件 `$AGL_DATA_ROOT/models/tin_ore_v2/best.pt`
- 大小 5,491,418 字节，SHA-256 `b6952cec960e044338d9cdd229b81b44870c6669f21cf32f9f7cefb6b4f5c37d`
- 来源：旧仓库 `albion_visual_gathering_agent` 的 spike-013，`runs/detect/experiments/spike-013-tin-ore-v2/output/tin_ore_state_v2/weights/best.pt`（被 Git 忽略，只在本机有一份；登记时旧仓库的提交是 `8cde630a`）。2026-09-27 训练。
- 用途：v0.1 复现采集基线的检测模型（#9 分拣，`docs/migration-map.md` 第 3 节）；#33 在本仓库重新评估了它（见“评估结果”）。
- 登记：Issue #8。本卡的数字都来自旧仓库的 `experiments/spike-013-tin-ore-v2/RESULT.md`、`PRETRAIN.md` 和训练输出的 `args.yaml`、`results.csv`；评估结果和固定阈值审计已在本仓库复现（#33）。

## 输出

YOLO 目标检测，输入为整张 1920×1080 游戏截图（推理时缩放到 960），两个类别：

| 类别编号 | 名称                   | 含义                                     |
| -------- | ---------------------- | ---------------------------------------- |
| 0        | `ore_t3_tin_available` | 可以采集的 T3 锡矿                       |
| 1        | `ore_t3_tin_after`     | 采集过、暂时不能采的锡矿（采后外观变化） |

检测框的坐标属于输入图像的像素坐标系；接入 agent 时要换算到客户区坐标并声明坐标系（`CLAUDE.md` 工程规则）。

## 训练数据

数据集 `tin_ore_state_v2`（清单里同名，`purpose = "training"`），52 张 1920×1080 整屏截图、106 个框：

| 划分 | 图片 | available 框 | after 框 | 场景组 |
| ---- | ---: | -----------: | -------: | -----: |
| 训练 |   44 |           61 |       29 |      8 |
| 验证 |    8 |            9 |        7 |      4 |

- 来源：24 张来自旧的 V1 冻结数据，28 张是 V2 新采的候选帧；其中 4 张是人工确认过的无目标负样本（标签文件为空）。
- 52 张都经过人工审阅和二次复核（旧仓库记录的是用户确认的标记，不是自动判断标签是否正确）。每张图的来源、划分、场景组、修订次数在数据集自带的 `export_manifest.csv` / `export_manifest.json` 里。
- 划分按场景组进行，没有一个组跨训练和验证。28 张 V2 新帧全部在训练集里；验证集的 8 张来自 V1 的历史场景。
- 复制到数据目录时只改了 `data.yaml`：删掉旧的绝对路径 `path:` 行，让数据集根目录就是 `data.yaml` 所在的目录（清单的 `changes` 字段）。

## 训练配置

- 框架：Ultralytics 8.4.163；Python 3.11.15，PyTorch 2.14.0+cu132；NVIDIA GeForce RTX 5060 Ti 16 GB。
- 起点：Ultralytics 官方预训练的 `yolo11n.pt`（旧仓库存档，SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`），不是 V1 的微调权重。
- 主要参数：`epochs=80`（跑满 80 轮，没有提前停止）、`imgsz=960`、`batch=4`、`patience=20`、`seed=0`、`deterministic=true`、`optimizer=auto`、`lr0=0.01`、`workers=0`、`device=0`、`amp=true`；数据增强用 Ultralytics 默认值（mosaic 1.0、fliplr 0.5、hsv_h/s/v 0.015/0.7/0.4、translate 0.1、scale 0.5、randaugment、erasing 0.4，最后 10 轮关闭 mosaic）。
- 训练用时约 0.076 小时，显存约 1.29 GB。`best.pt` 由 Ultralytics 按验证集的综合指标选出。

## 评估结果

Ultralytics 对 `best.pt` 在 8 张验证图上的最终评估（开发验证，不是独立测试）：

| 类别      | 实例 | 精确率 | 召回率 | mAP50 | mAP50-95 |
| --------- | ---: | -----: | -----: | ----: | -------: |
| available |    9 |  0.931 |  1.000 | 0.995 |    0.830 |
| after     |    7 |  0.975 |  0.714 | 0.715 |    0.466 |
| 合计      |   16 |  0.953 |  0.857 | 0.855 |    0.648 |

固定阈值的逐框核对（IoU ≥ 0.5，按类别匹配，NMS IoU 0.7；先在置信度 0.01 下预测，再按各阈值筛选）：

| 置信度阈值 | 类别      |  TP |  FP |  FN |
| ---------: | --------- | --: | --: | --: |
|       0.25 | available |   9 |   0 |   0 |
|       0.25 | after     |   4 |   0 |   3 |
|       0.50 | available |   9 |   0 |   0 |
|       0.50 | after     |   2 |   0 |   5 |

### 在本仓库复现（#33）

```powershell
uv run --group detect python -m agl_agent.baseline_eval          # in the repository root
uv run --group detect pytest packages/agent/tests/test_baseline_eval_real.py
```

- 环境：Python 3.14.10、torch 2.15.0+cu132、Ultralytics 8.4.240（可选依赖组 `detect`；训练时用的是 8.4.163，见下面“版本的影响”），RTX 5060 Ti。命令先按资产清单校验权重和数据集，再运行 Ultralytics 的 `val`（imgsz 960、batch 8、NMS IoU 0.7）和本仓库自己实现的固定阈值审计（`agl_agent.baseline_eval.audit`），旁边列出上面两张表的数值和差值。
- 结果（2026-12-19，Ultralytics 8.4.240，#54）：默认的半精度评估，P 和 R 每类和整体都和上表一致；mAP50 和 mAP50-95 有细小差值，最大 0.005，都在 0.01 的容差以内。固定阈值审计的 TP、FP、FN 完全一致，退出码 0。

  | 类别      | mAP50（差值）   | mAP50-95（差值） |
  | --------- | --------------- | ---------------- |
  | available | 1.000（+0.005） | 0.834（+0.004）  |
  | after     | 0.713（−0.002） | 0.465（−0.001）  |
  | 合计      | 0.856（+0.001） | 0.649（+0.001）  |

- 结果（2026-12-18，Ultralytics 8.4.163，#33）：同样的命令，每类和整体的 P、R、mAP50、mAP50-95 和上表**完全一致**，审计也完全一致。
- 精度的影响：上表来自训练结束时对 `best.pt` 的最终评估，那一步开着 AMP，用半精度（FP16）推理，所以命令默认也用半精度。加 `--fp32` 用全精度时，P、R、mAP50 不变，mAP50-95 高约 0.02（available 0.851、after 0.486、整体 0.669），超出 0.01 的容差，命令返回 1。原因是半精度下框的坐标略粗，只影响高 IoU 阈值的 mAP50-95。审计和旧审计脚本一样用全精度预测。
- 版本的影响：指标计算在 Ultralytics 版本之间有细小变化。训练时的 8.4.163 和旧报告完全一致；Dependabot 的 PR #49 把 `detect` 组升到 8.4.240 后，#54 决定接受这个版本并重跑评估（上面 2026-12-19 的结果）；#33 时用 8.4.245 试过一次，结果和 8.4.240 的整体指标相同。`detect` 组精确固定版本，Dependabot 忽略 `ultralytics`、`torch`、`torchvision`（`.github/dependabot.yml`）；要升级时手动改版本、重跑评估，并在同一个 PR 里更新本卡。
- 副作用：Ultralytics 会在数据集的 `labels/` 下写 `val.cache`（清单已用 `ignore` 排除；它只按文件大小和时间判断是否过期，所以命令每次先删掉它，让标签总是从校验过的文件读取），第一次运行会从 ultralytics.com 下载 `Arial.ttf` 到配置目录（默认 `$AGL_DATA_ROOT/cache/ultralytics`，可用 `YOLO_CONFIG_DIR` 或 `--config-dir` 改）。命令在导入 Ultralytics 之前设 `YOLO_OFFLINE=1` 并关掉它默认开启的使用统计（`sync=False`）。

## 独立测试集（#64）

数据集 `tin_ore_holdout_v2`（数据卡 `docs/datasets/tin_ore_holdout_v2.md`）。待补：标框和审核完成后运行下面的命令，把结果和旧验证集并列写在这里。

```powershell
uv run --group detect python -m agl_agent.baseline_eval --dataset tin_ore_holdout_v2
```

## 已知局限

- **旧验证集偏乐观**：验证集只有 8 张、16 个框，而且在旧项目的模型开发中已经用过多次，验证集同时用来选 `best.pt`。上面的数字偏乐观，不能当作真实表现。独立测试集由 #45 收集，#64 标框并评估（见“独立测试集（#64）”）。
- **after 类弱**：在 0.5 阈值下 7 个 after 框只检出 2 个；采后状态的判断不能只依赖这个模型。
- **场景覆盖窄**：只有锡矿两类，数据来自少数几个地点；部分训练和验证图的地形相似，换地点、换时间（光照）、换画质设置后的表现未知。
- **验证集没有误报不代表实际误报率低**：8 张图里 0 个 FP，样本太少。
- 只在 1920×1080 整屏截图上训练和验证过；其他分辨率或客户区裁剪后的表现未知。
- V1 和 V2 的标签有改动，两者的指标不能直接比较。

## 许可证

- **训练框架和预训练权重**：Ultralytics 的代码和官方预训练模型（包括 `yolo11n.pt`）以 AGPL-3.0 发布，另有商业的企业许可证。Ultralytics 的立场是：用它的框架训练、从它的预训练权重微调得到的模型同样受 AGPL-3.0 约束。本卡按这个立场处理 `tin_ore_v2`：把它当作 AGPL-3.0 的衍生物。这不是法律意见。
- **对本项目的影响**：
  - 权重只放在本机数据目录，不进仓库、不分发（ADR 0006），目前不触发 AGPL 的分发义务。
  - 本仓库暂不附开源许可证（ADR 0002）。以后要分发这个权重，先做许可证审查并写进对应的 Issue。
  - #33 引入 Ultralytics 之前做了许可证审查（结论在 #33 的评论里）：只在本机运行、不分发，目前不触发 AGPL 的义务；Ultralytics 只放在可选依赖组 `detect`，只有 `agl_agent.baseline_eval.runner` 在运行时导入它。按保守解释，导入它的代码将来要附许可证时只能选和 AGPL-3.0 兼容的许可证，决定仓库许可证时要考虑这一点。
  - 想避开 AGPL 的话，可以把权重导出成 ONNX 再用 onnxruntime 推理；导出物是否仍算衍生物，同样按上面的立场处理，届时一起审查。
- **训练数据**：截图是 Albion Online 的游戏画面，版权属于游戏开发商。数据集只放在本机，不分发；仓库里只有文件清单（文件名、大小、哈希），不含图像和标签内容。
