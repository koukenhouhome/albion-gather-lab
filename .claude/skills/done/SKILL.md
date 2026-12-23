---
name: done
description: PR 合并后的收尾（在主目录会话里调用）：完成合并后的检查，删除该 Issue 的工作树和本地分支，把主目录同步到最新的 main。用法：/done <Issue 编号>
argument-hint: <Issue 编号>
disable-model-invocation: true
---

要收尾的 Issue：$ARGUMENTS

流程和约定以 `docs/WORKFLOW.md` 为准，本技能只说明操作步骤。合并由用户执行；PR 还没合并时不要合并，停下来告诉用户。

## 0. 确认是在主目录会话里

`/done` 在主目录会话（调度会话）里调用：一个会话不能删除自己所在的目录，`workspace.mjs done` 在要删除的工作树里运行时也会拒绝。

先运行 `git rev-parse --show-toplevel`。结果不是主目录、而是某个工作树（`<主目录>-<任意编号>`，不只是要收尾的那一个）时，说明这是一个 Issue 的专属会话：**停下来**，不运行后面的步骤，告诉用户原因，并请用户到主目录会话里输入 `/done <编号>`。在别的 Issue 的工作树里也不能做：第 3 节的命令要在主目录运行，用的是主目录里最新的脚本。

## 1. 确认已经合并

```powershell
gh issue view <编号> --json state,title
git -C <工作树目录> branch --show-current          # the issue's branch name
gh pr list --head <分支名> --state all --json number,title,state,mergedAt
```

按分支名找 PR（不要按正文里出现的编号搜索，会匹配到别的 PR）。确认 PR 的状态是 `MERGED`、Issue 的状态是 `CLOSED`。PR 已合并但 Issue 还开着时，告诉用户，不要自己关闭。

## 2. 完成合并后的检查

读 PR 正文“风险与后续”下的 `### 后续`（没有这个小节的旧 PR，读整个“风险与后续”）：`gh pr view <PR 编号> --json body | ConvertFrom-Json`。里面写了“合并后”要做的事（例如只有合并到 `main` 才能验证的内容）就逐项完成，并在汇报里写明结果；做不了的写明原因。

再读 `### 决定记录`（#13）：“跟进”一列写的 Issue 都要已经存在（`gh issue view <编号> --json state,title`）；写着“另开 Issue”却没有链接的，汇报时列出，先问用户再建。

## 3. 归档专属会话，再删除工作树和分支，同步主目录

**先归档，再删除。** Windows 不允许删除正被进程当作当前目录的文件夹：这个 Issue 的专属会话（工作目录是该工作树）即使空闲也一直占用着目录，不归档就删不掉（Wakarito #53）。

**默认执行**（`docs/WORKFLOW.md` 第 4 节第 6 条）：用户调用 `/done` 就是同意归档空闲的会话、删除工作树和分支、快进主目录，下面这些步骤不再逐项询问。遇到写着“停下来”的情况才停。

1. 归档之前先确认脚本不会拒绝：工作树里没有未提交的改动（`git -C <工作树目录> status --short` 没有输出），本地分支没有 PR 里没有的提交（本地最新提交就是 PR 合并时的最新提交，或者是它的祖先：点过 Update branch 后工作树没同步时就是这样，脚本会照常删除并提示落后了几个提交）。提交号不相等时，在主目录运行 `git fetch origin pull/<PR 编号>/head`，再运行 `git merge-base --is-ancestor <本地最新提交> <PR 合并时的最新提交>`，退出码为 0 才算通过。有问题就**停下来**告诉用户，不要归档。
2. 用 `mcp__ccd_session_mgmt__list_sessions`（`linked: true`，必要时不加）找出工作目录是该工作树的、还没归档的会话（专属会话，以及其他以该目录为工作目录的会话）。
3. 其中有会话正在运行（不是空闲）时，**停下来**告诉用户：归档会打断它，由用户决定等它结束还是直接归档。都空闲时直接用 `mcp__ccd_session_mgmt__archive_session` 归档，记下归档了哪些，汇报时列出。
4. Claude 归档不了的会话（命令行里开的）和用户自己在这个目录里开的终端、正在运行的程序（例如工作台服务、录屏进程），**停下来**请用户关闭；等用户确认后再继续。

然后在主目录运行：

```powershell
git pull --ff-only                      # run the latest script: the merged PR may have changed it
node scripts/workspace.mjs done <编号>
```

先同步主目录，是因为运行的是主目录里的脚本；不同步的话，用的还是合并之前的版本。主目录不在 `main` 上或有改动时 `git pull --ff-only` 会失败：停下来告诉用户。

脚本只在以下条件都满足时才删除，否则拒绝并说明原因：

- 该分支有已合并的 PR；
- 工作树里没有未提交的改动；
- 本地分支的提交都在 PR 里：本地最新提交就是 PR 合并时的最新提交，或者是它的祖先（落后时照常删除，并在输出里写明落后几个提交，通常是 Update branch 生成的合并提交）；本地有 PR 里没有的提交（合并后又有新提交）时拒绝。判断落后要用 `git fetch origin pull/<PR 编号>/head` 取回 PR 的最新提交，取不到（例如离线）时也拒绝；
- 不是在要删除的工作树里运行。

脚本拒绝时不要绕过：不用 `git worktree remove --force`，不手动删除目录，不用 `git branch -D` 自己删分支。把原因告诉用户。删除到一半失败时（Windows 上文件被占用），脚本会给出手动清理的命令：把它转告用户，由用户决定是否运行。

目录删不掉时（脚本输出“目录没有删掉”并附系统给出的原因，通常是被占用），说明还有会话或程序在用这个目录：请用户按提示归档或关闭，不要自己删。

工作树里的 `.work\`（截图原件和草稿，Wakarito ADR 0032）被 `.gitignore` 忽略，不算未提交的改动，随工作树一起删除（工作树里的 `.venv` 也一样，每个工作树各有一份，`uv sync` 可以重建）；截图已经上传到 Issue 和 PR，原件不再需要。

Windows 上 `git worktree remove` 不删目录联接（npm 在 `node_modules` 里建的链接），会留下一个没有文件的空目录。脚本会把这个空目录删掉；目录里还有文件时不删，列出这些文件并以退出码 1 结束：把清单转告用户，不要自己删。

删除后，脚本在主目录位于 `main` 且没有改动时，把它快进到最新的 `origin/main`；否则只提示，不动主目录。运行完再确认一次工作树目录确实不存在了。

## 4. 汇报

- 完成了哪些合并后的检查；
- 里程碑：用 `gh issue view <编号> --json milestone --jq .milestone` 看这个 Issue 的里程碑（没有则跳过）；再用 `gh api repos/{owner}/{repo}/milestones --jq '.[] | select(.title=="<名称>") | [.number, .open_issues, .closed_issues] | @tsv'` 查。未关闭数为 0 时，提示用户这个里程碑的 Issue 已全部关闭，是否关闭由用户决定；**不要自行关闭里程碑**（`gh api -X PATCH .../milestones/<号> -f state=closed` 只在用户明确要求后运行）；
- 删除了哪个工作树和分支，主目录是否已同步；脚本提示本地分支落后于 PR 的最新提交时，转告用户：验收时工作树可能没有按 `docs/WORKFLOW.md` 第 4 节第 1 步同步；
- `git worktree list` 的现状；
- PR“风险与后续”里还没处理的后续事项（要另开 Issue 的先问用户）；
- 归档了哪些会话（名字和标题，第 3 节默认执行）；还有哪些要由用户自己关闭。
