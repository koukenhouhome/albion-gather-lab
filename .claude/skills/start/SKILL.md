---
name: start
description: 开始处理一个 albion-gather-lab Issue：指派，从最新的 main 新建分支和同级工作树，再交接给以工作树为工作目录的专属会话。用法：/start <Issue 编号>
argument-hint: <Issue 编号>
---

要开始处理的 Issue：$ARGUMENTS

流程和约定以 `docs/WORKFLOW.md` 为准，本技能只说明操作步骤。用户说“开始处理 #编号”时也按这里执行。

主目录（放 `.git` 文件夹的那个目录）永远停在 `main`：不在里面编辑、提交、切换分支。每个 Issue 在自己的同级工作树（worktree）里处理（Wakarito ADR 0016）。

## 1. 读 Issue，确定分支名

1. 读取：`gh issue view <编号> --json title,body,state,labels,assignees`。Issue 已关闭，或带 `status:needs-decision`、`status:blocked` 标签时，停下来告诉用户。
2. 类型按标题前缀：【功能】`feat`、【缺陷】`fix`、【文档】`docs`、【重构】`refactor`、【测试】`test`、【维护】`chore`（构建用 `build`，CI 用 `ci`）。
3. 英文名：2–4 个小写英文单词，用连字符连接，例如 `stale-frame-drop`。
4. **查里程碑**：`gh issue view <编号> --json milestone --jq .milestone.title`，再列出各里程碑的未完成数：`gh api repos/{owner}/{repo}/milestones --jq '.[] | [.title, .open_issues, .closed_issues] | @tsv'`。“当前最早的未完成里程碑”按顺序 `v0 手眼骨架` → `v0.1 Claude 在环采集` → `v0.2 规则 agent 自主采集` 找第一个还有未关闭 Issue 的。
   - Issue 不在这个里程碑里（或属于产品类却没有里程碑）：先停下来提醒用户，说明它属于哪个里程碑、当前最早的是哪个，请用户确认是否先做，再继续；
   - 流程类 Issue 没有里程碑是正常的，不提醒。
5. 验收标准还没有编号时，先按 `/issue` 的“更新”步骤补上编号。

## 2. 指派并新建工作树

```powershell
gh api user --jq .login   # must equal the CLAUDE_GH_USER variable, otherwise stop and tell the user
gh issue edit <编号> --add-assignee '@me'
node scripts/workspace.mjs start <编号> <类型> <英文名>
```

- 脚本先 `git fetch`，再从最新的 `origin/main` 新建分支 `<类型>/<编号>-<英文名>` 和目录 `<主目录>-<编号>`（例如 `D:\src\albion-gather-lab-12`），建好素材目录 `.work/evidence/before/`、`.work/evidence/after/`、`.work/drafts/`（被 `.gitignore` 忽略，Wakarito ADR 0032），然后运行 `npm ci`；工作树里有 `pyproject.toml` 时再运行 `uv sync`。
- **在前台运行这条命令，并把工具的超时设到 10 分钟**（600000 毫秒；默认只有 2 分钟，冷缓存时可能被截断），和第 3 节的交接在用户发起的同一轮里完成。不要放在后台：后台任务结束时应用会自动唤醒会话，那一轮不是用户发起的，应用会拒绝新开会话（Wakarito #54）。
- 本仓库的 `node_modules` 很小（只有 prettier 和 pyright），`npm ci` 很快；`uv sync` 在空缓存时约 7 秒，有缓存时不到 1 秒（Issue #3 实测，工作区还没有第三方运行时依赖；加入 PyTorch 后会变长）。
- **超时的退路**：命令超时或被截断时，工作树和分支可能已经建好，而依赖没装完。先看 `git worktree list` 里有没有这个工作树，并确认没有 `npm`、`node`、`uv` 进程还在这个目录里运行（`Get-Process node, uv`）；没有了再在工作树目录里无条件重新运行 `npm ci`，有 `pyproject.toml` 时再运行 `uv sync`（都可以重复运行；同样前台、超时 10 分钟）。依然不行时停下来，把原因告诉用户。不要自行改成后台运行、跳过安装或换别的办法。依赖装好后，请用户确认一句再新开会话：那一轮是用户发起的，应用才允许。
- 脚本在主目录和任何工作树里都可以运行。
- 目录或分支已经存在时脚本会拒绝，并且不改动任何东西。不要绕过：把原因告诉用户，由用户决定是继续用已有的工作树，还是先清理。

## 3. 交接给这个 Issue 的专属会话

默认做法（不强制，见 `docs/WORKFLOW.md` 的“两种会话”）：主目录会话是调度会话，只负责讨论、`/issue`、`/start`、`/done`；实现交给一个以工作树为工作目录的专属会话。

1. **先把结论写进 Issue**：专属会话看不到这个会话的对话，Issue 是两边共同的依据。讨论出来但还没写进 Issue 的决定，先用 `/issue <编号>` 更新，再交接。
2. **写开场说明**，包含：
   - Issue 编号和标题，以及所属的里程碑（没有则写“无（流程类）”）；
   - 工作树目录和分支名；
   - Issue 里的决定和验收标准的要点（完整内容让它自己读 Issue）；
   - 主目录会话里讨论过、但不适合写进 Issue 的补充（例如已知的坑）；
   - **先讲解、再动手**：在实现之前，先结合例子讲解这个 Issue（每条验收标准配一个“操作 → 看到什么”的例子），遇到 Issue 里没定的实现层面的决策时用选项询问（推荐项排第一，写出业界常规做法），用户回答后写进 Issue 的“决定”字段并发一条评论；没有要决策的事时讲解完直接继续。完整规则见 `docs/WORKFLOW.md` 第 2 节“先讲解、再动手”；
   - 界面或画面会有变化时：改代码之前先用工作台截“修改前”（或用用户提供的截图），放进 `.work/evidence/before/`（见第 4 节）；
   - 停止点：做到 `npm run verify` 通过并汇报为止，推送和创建 PR 等用户在那个会话里调用 `/pr`；
   - 让它先运行 `git rev-parse --show-toplevel` 和 `node scripts/workspace.mjs check <编号>` 确认位置；位置不对时不要在那里改文件，并在汇报里写明实际的工作目录。
3. **在工作树目录里新开会话**：
   - 能新开会话时（Claude 桌面应用，有 `start_session` 工具）：第 2 节的命令前台运行结束后，在同一轮里直接新开一个会话，**必须写明工作目录**：`cwd` 填工作树目录，`use_worktree` 填 `false`（工作树已经由脚本建好，不要让应用再建一个），`context` 用 `fresh`，把开场说明作为任务交给它。用户调用 `/start` 就是要求新开会话，所以直接开（`initiation` 填 `user_asked`），不要用“先问用户”的卡片方式（`offer`）：卡片方式带不了 `cwd`，会话会开在主目录里。然后告诉用户新会话的名字。
   - 不能新开会话时（命令行，或应用拒绝）：把工作树目录和开场说明交给用户，由用户在那个目录里开会话（命令行：先进入工作树目录，再运行 `claude`）。
4. **交接之后**，这个会话不再改这个 Issue 的工作树，除非用户明确要求。用户想在这个会话里直接做时也可以（不强制），按第 4 节做。
5. **轻量通道的 Issue 不交接**（#95，`docs/WORKFLOW.md` 第 2 节“轻量通道”）：决定都已写进 Issue、预计只改 `docs/` 下的 Markdown（`docs/models/` 除外）或根目录 `README.md` 时，跳过第 1–3 步，由这个会话直接在工作树里做（第 4 节），不做“先讲解”，做到 `npm run verify:docs` 通过、提交后汇报。拿不准时按完整流程交接。交接模板本身的写法归 #82。

## 4. 之后都在工作树里做

- **先讲解、再动手**（`docs/WORKFLOW.md` 第 2 节）：读完 Issue 和相关代码，讲解背景、现状、目标、范围外，每条验收标准配一个例子；有实现层面的决策就用选项询问，回答后按 `/issue` 的“更新”步骤写进“决定”并发评论；没有就直接继续。大方案已经在 `/start` 之前定好（`status:needs-decision` 的 Issue 不能开始），这里只处理实现细节。
- 专属会话的工作目录就是工作树：命令直接运行，不需要先 `cd`。
- 在主目录会话里直接做时，会话的工作目录不会自动跟着变：编辑文件用工作树里的绝对路径，每条命令都先进入工作树目录（`cd <工作树目录> && ……`）。
- 不在主目录里编辑文件、提交或切换分支；也不要改动别的 Issue 的工作树。
- **“修改前”的证据**（Wakarito ADR 0032）：界面或画面会有变化时，改代码之前用工作台的 `screenshot` 工具截“修改前”（加 `save_as`，用法见 `docs/WORKBENCH.md`），或者用用户提供的截图，放进 `.work/evidence/before/`；和 Issue 的“现状”不一致时停下来问用户。没有截图时，“前后对比”按 `/pr` 第 3 节写“无（原因：……）”。
- 可以在工作树的分支上提交；提交前先确认位置：`node scripts/workspace.mjs check <编号> && git add -A && git commit -F <提交信息文件>`。提交信息末尾的尾注按用户的全局指令写（`Machine:` 行放在 `Co-Authored-By:` 之前）。

## 5. 停止点

- 调度会话：交接完成后，告诉用户工作树目录、分支名和专属会话的名字，然后停下来。
- 做实现的会话：讲解 Issue（有决策时询问并写进 Issue）→ 实现 → 在工作树里运行 `npm run verify` 并通过 → 向用户汇报改了什么、验证结果和工作树目录，然后停下来。

不推送，不创建 PR：这两步只在用户调用 `/pr` 时进行。
