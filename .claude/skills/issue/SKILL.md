---
name: issue
description: 按本仓库的 Issue 表单创建或更新 Issue（缺陷、功能、任务）。用法：/issue <要记录的问题或需求>，或 /issue <编号> 更新已有 Issue
argument-hint: <问题或需求 | Issue 编号>
---

要记录或更新的内容：$ARGUMENTS

流程和约定以 `docs/WORKFLOW.md` 为准，本技能只说明操作步骤。

## 创建

1. **判断类型和模块**：缺陷、功能，或任务（文档、重构、测试、维护）；模块为 `contracts`、`io`、`agent`、`workbench`、`data` 中的一个或多个（`data` 指模型、数据集、清单）。改流程、技能、钩子、仓库工具的任务不属于任何模块。
2. **读取对应的表单**：`.github/ISSUE_TEMPLATE/1-bug.yml`、`2-feature.yml` 或 `3-task.yml`。不要凭记忆写结构。
3. **按表单生成正文**：每个字段写成 `### <label>`，顺序与表单一致，和网页提交后的样子相同。
   - 复选框字段写成 `- [ ] <选项>`；
   - “验收标准”从 1 开始编号：`- [ ] 1. …`、`- [ ] 2. …`。PR 的验收条目会用“（标准 N）”指向这些编号；
   - 有默认值（`value`）的字段，暂时没有新内容就保留默认值；
   - 选填字段没有内容时写“无（原因）”，不要硬凑内容。
4. **缺陷要先复现**：
   - 能复现的，先按步骤实际复现一次，再写“复现步骤”，需要命令时给出可以直接复制的 PowerShell 命令；
   - “环境”写明提交号、Windows 版本、显示缩放、游戏窗口模式和分辨率、截屏后端；
   - 日志里不能出现密钥、令牌和账号信息（ADR 0002）；本机绝对路径可以保留，不用改写（ADR 0008）。
5. **现状和调查结论**：功能、任务写“现状”，缺陷写“调查结论”。读代码确认，分开写“已验证”（附依据：哪个文件哪一行）和“推测”。
6. **复现截图**（按情况，不强制；规则见 `docs/WORKFLOW.md` 第 3 节“截图和证据”）：
   - 现象在画面上看得见时：用工作台的 `screenshot` 工具截一张（加 `save_as`，返回的 `saved_path` 是文件路径，用法见 `docs/WORKBENCH.md`），或者用用户提供的截图；
   - 逻辑问题、画面上看不出的，或者工作台、游戏没有运行时，不截，在“证据”或“现状”里写“无（原因：……）”。
7. **上传截图**（Wakarito ADR 0032）：截图直接从它所在的位置用 `--attach` 上传，不用复制到别处：
   - 正文里写成 `![说明](./x.png)`，在正文草稿所在的目录运行 `gh`（`--body-file` 里的路径相对于草稿所在目录）；上传后路径会被换成 `https://github.com/user-attachments/assets/<id>`；
   - 上传后运行 `node scripts/evidence-md.mjs link <草稿>` 把图片包成 `[![说明](地址)](地址)`（点击能打开原图），再用 `gh issue edit <编号> --body-file <草稿>` 写回；
   - 注明来源（工作台截屏：提交号 / 用户提供 / 录像帧）。游戏截图可以直接上传，不需要遮挡（ADR 0002）；但不能含密钥、令牌和账号信息，附件不进仓库。
8. **里程碑**：产品类 Issue（功能、缺陷，以及属于某个版本的文档、测试）创建时设置里程碑；流程类 Issue（改流程、技能、钩子、仓库工具的维护）不设。含义见 `docs/WORKFLOW.md`。
   - 先查现有里程碑：`gh api repos/{owner}/{repo}/milestones --jq '.[].title'`。已有 `v0 手眼骨架`、`v0.1 Claude 在环采集`、`v0.2 规则 agent 自主采集`，不要新建；
   - 拿不准属于哪一个里程碑、或算不算流程类时，问用户，不要猜。
9. **方案选项当场定**（就绪的定义，Definition of Ready，#82）：Issue 里有方案选项时，创建的当场用选项问用户（推荐项排第一，写理由和业界常规做法），把选择和理由写进“决定”。用户暂时不想定时，“决定”写“待决定”，并加标签 `status:needs-decision`。不要只写“待决定”却不加标签：`/start` 会因此停下来再问一次。
10. **标题**：`【类型】模块：详细描述`，写到半年后只看标题也能想起是什么事。
11. **语言**：中文正文，技术术语按全局规则标注；区分“已验证（附依据）”“推测”“建议”。
12. **核对账号后创建**：

```powershell
gh api user --jq .login   # must equal the CLAUDE_GH_USER variable, otherwise stop and tell the user
gh issue create --title "<标题>" --body-file <草稿文件> --label "type:<type>" --label "area:<area>" --milestone "<里程碑名>"   # omit --milestone for process issues
```

类型标签：缺陷 `type:bug`、功能 `type:feature`、文档 `type:docs`、重构 `type:refactor`、测试 `type:test`、维护 `type:chore`。模块标签：`area:contracts`、`area:io`、`area:agent`、`area:workbench`、`area:data`。
有截图时加 `--attach <图片>`（每张一个，按第 7 步）。草稿文件放在会话的临时目录（这时还没有工作树，没有 `.work/`），用 UTF-8 保存。创建时不指派负责人，开始处理时再指派。

用户调用 `/issue` 就是同意创建。如果是你在工作中自己发现的新问题，先问用户是否要建 Issue。

## 更新（调查、选项、决定）

1. 读取当前正文：`gh issue view <编号> --json body --jq .body`。
2. 只修改对应字段，保留其他内容，再用 `gh issue edit <编号> --body-file <文件>` 写回；新增截图时加 `--attach`（按创建的第 7 步）。
   - 验收标准已有的编号不改：新增的接着往后编，不再需要的用删除线标出并注明原因，不重新编号；
   - 验收标准还没有编号的旧 Issue，按原顺序补上编号。
3. 里程碑有变化时用 `gh issue edit <编号> --milestone "<名称>"`（去掉用 `--remove-milestone`），并在评论里写明原因。
4. 另发一条简短评论说明改了什么，例如“已补充调查结论和方案选项，等待决定”，让时间线上留下记录。
5. 方案选项写好、等用户选择时加标签 `status:needs-decision`；用户决定后去掉该标签，把决定和理由写进“决定”字段。影响长期架构的决定另写 ADR（`docs/adr/`）。
