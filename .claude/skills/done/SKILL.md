---
name: done
description: PR 合并后的收尾（在主目录会话里调用）：完成合并后的检查，删除该 Issue 的工作树和本地分支，把主目录同步到最新的 main。可以一次给多个编号。用法：/done <Issue 编号>...
argument-hint: <Issue 编号>...
disable-model-invocation: true
---

要收尾的 Issue：$ARGUMENTS（可以是多个编号，例如 `86 87 95`，按顺序逐个收尾）

几个 Issue 共用一个工作树时（#115）只给主编号；给了并入的编号，脚本会提示主编号是哪个，改用主编号重新运行。PR 的验收框没有勾完不影响收尾，不用提醒。

流程和约定以 `docs/WORKFLOW.md` 第 4 节为准，本技能只说明操作步骤。合并由用户执行；PR 还没合并时不要合并，停下来告诉用户。

确定性的检查都在脚本里（`scripts/workspace.mjs done`），本技能只调用它、处理例外。**整个 `/done` 最多问用户一次**（#16）：受阻的东西在第 2 节一次列全，用户确认一次后全部处理。`/done` 可以重复运行：中断后再运行，已完成的步骤不再重做。

## 0. 确认是在主目录会话里

先运行 `git rev-parse --show-toplevel`。结果不是主目录、而是某个工作树（`<主目录>\.claude\worktrees\<任意编号>`，旧的在 `<主目录>-<任意编号>`）时，**停下来**，告诉用户原因，请用户到主目录会话里输入 `/done <编号>`：一个会话不能删除自己所在的目录，第 3 节的命令也要用主目录里最新的脚本。

## 1. 试运行（预检查）

```powershell
git rev-parse HEAD                      # note this commit: pass it to --since in section 3
git pull --ff-only                      # run the latest script: the merged PR may have changed it
node scripts/workspace.mjs done <编号>... --dry-run
```

主目录不在 `main` 上或有改动时 `git pull --ff-only` 会失败：停下来告诉用户。

试运行不改任何东西，每个编号输出一份 JSON：`ok`、`problems`（拒绝的原因）、工作树 `path`、`branch`、`registered`（Git 是否还登记着这个工作树；`false` 表示上一次删到一半）、`started`（上一次收尾通过检查后没有做完，这次会接着做）、`lock`（锁的原因）、`pr`、`commitsInPr`、`behind`、`uncommitted`、`issueState`、`milestone` 和 `milestoneOpen`（里程碑还剩几个未关闭）、`followUps`（PR 的 `### 后续` 按执行者分好：`claude`、`user`、`issue`、`untagged`，另有 `decisions` 是 `### 决定记录` 的原文）、`doneComment`（上一次 `/done` 留的检查记录）、`holders`（可执行文件或命令行在工作树里的进程）。PR 或工作树有多个 Issue 时另有 `issues`：每个 Issue 的状态、里程碑和 `linked`（PR 有没有关联它）。

- `ok` 为 `false` 的编号：把 `problems` 原样告诉用户，这个编号**不收尾**（其余编号照常）。脚本拒绝的情况（有未提交的改动、本地有 PR 里没有的提交、PR 没合并、取不到 PR 的最新提交、锁不是 `start` 加的、路径经过链接）不放宽，也不绕过：不用 `git worktree remove --force`，不自己解锁，不手动删目录，不自己 `git branch -D`。
- Issue 还开着（`issueState` 或 `issues` 里的 `state` 不是 `CLOSED`）：告诉用户，不要自己关闭。`linked` 为 `false` 的是清单里有、PR 却没有关联的：可能是中途拆出去的，也可能是漏写了 `Closes`，写进汇报，不阻止收尾。

## 2. 列出受阻的东西，最多问一次

对每个要收尾的工作树：

1. 用 `mcp__ccd_session_mgmt__list_sessions` 找出工作目录是该工作树、还没归档的会话（先 `linked: true`，找不到再不加）。分成：空闲的；开着 Remote Control 的（`remoteControlActive`）；正在运行的；命令行里开的（Claude 归档不了）。
   - **在主目录里运行的专属会话**（远程操作时的交接，#115）：再找工作目录是主目录、标题以 `#<编号>` 开头（后面是 `+`、`【` 或空格，`#80` 不匹配 `#801`）的会话。标题只是线索，不当作证明：每一个都放进下面的提问，请用户确认后才归档。当前会话、标题以“调度”开头的会话不算，永远不归档。
2. 试运行的 `holders`：在工作树里运行的程序（例如工作树 `.venv` 里的 Python 跑着工作台或录像）。
3. **开在屏幕上的会话**（#119）：用 `mcp__ccd_window__get_window_layout` 查上面要归档的会话是否在 `main_window` 的 `panes` 或 `popout_windows` 里；应用拒绝归档正开在屏幕上的会话，窗口隐藏时也查。开在主窗口里的列进提问，写明“会把桌面的主窗口切到调度会话”；开在弹出窗口或分屏里的不自动处理，请用户自己关掉。
4. 只把“当前目录”放在工作树里的终端，Windows 不用管理员权限查不到，这里不列；第 3 节删不掉时再报告，不提权。

**全部空闲、没有 Remote Control、没有占用进程、没有开在屏幕上，也没有在主目录里运行的专属会话**：不问，直接进入第 3 节（调用 `/done` 就是同意归档空闲的会话、删除工作树和分支、快进主目录，`docs/WORKFLOW.md` 第 4 节第 6 条）。

**否则问一次**，把所有编号的受阻项放进同一个问题：每项写会话链接或进程（PID、名字、路径）和原因，说明确认后会做什么（断开 Remote Control、停止会话、结束进程、切走桌面画面，然后归档、删除）。命令行里开的会话 Claude 处理不了，请用户自己关掉。用户不同意的编号跳过，其余照常。

## 3. 合并后的检查，归档，删除

逐个编号按顺序做：

1. **合并后的检查**：`followUps.claude` 里的条目逐项完成；`doneComment` 里已经记为完成的不再重做（重复运行时）。做完在 PR 下发一条评论记录结果，第一行写 `<!-- done-checks -->`，每项写成 `- [x] <条目>：<结果>` 或 `- [ ] <条目>：<为什么做不了>`；重复运行时发新的一条，只写这次新做的。
   - `followUps.user`：不做，汇总进第 4 节的清单交给用户。
   - `followUps.issue`：核对写了链接的 Issue 都存在；没有链接的先问用户再建（并进第 2 节那一次提问）。
   - `followUps.untagged`（旧 PR 没有执行者标记）：判断能否由 Claude 完成；要登录网页、在游戏里操作的归给用户。
   - `followUps.decisions`（#13）：“跟进”一列写的 Issue 都要已经存在（`gh issue view <编号> --json state,title`）；缺的列进汇报，先问用户再建。
2. **补充改进收集箱**（#118，分工见 `docs/WORKFLOW.md` 第 3 节“改进收集箱”）：补上验收中发现的不顺，不用问用户。
   - 读 `gh issue view 117 --json state,body,comments`（格式以正文的“写什么”为准；已经关闭时跳过这一步）和 PR 的评论（`gh pr view <PR 编号> --json comments`）。材料是评论里的失败项和复验，加上用户在本会话里提到的不顺。
   - 只写还不确定值不值得做的，每条有链接或数据；已经写进 PR 的“后续”“决定记录”、已经建了 Issue、`/pr` 已经写过的（标记 `<!-- inbox: pr <PR 编号> -->` 的评论）不写。同一个 PR 和 `/pr` 写的合计最多 3 条；没有就不写。
   - 有的话在 #117 发一条评论，第一行写标记 `<!-- inbox: done <PR 编号> -->`，第二行写来自哪个 PR 的 `/done`。**重复运行时**：#117 里已经有这个标记的评论，就只写它里面没有的新内容；没有新内容就不发。
3. **备份数据库**（#138）：这次收尾的编号全部检查完之后，在主目录里只备份一次，放在归档和删除之前。编号按收尾的顺序写，共用工作树的 Issue 也都写上；第一个编号进文件名，其余写进说明文件：

   ```powershell
   uv run python -m agl_workbench.db backup --reason issue --issue <编号> <编号>… --if-changed
   ```

   按退出码写进汇报，**哪一种都不阻止收尾**（数据库不在工作树里，删除工作树不影响它）：

   | 退出码和输出                              | 汇报里写什么                                                                   |
   | ----------------------------------------- | ------------------------------------------------------------------------------ |
   | 0，`backed up: …`                         | 备份文件名，“检查通过”                                                         |
   | 0，`skipped: nothing has changed since …` | 从哪一份备份以来没有变化，跳过                                                 |
   | 3                                         | 还没有数据库，跳过                                                             |
   | 2                                         | 没有设置 `AGL_BACKUP_ROOT`，没有备份；请用户按 `docs/modules/database.md` 设置 |
   | 1 或其他                                  | 备份失败和原因（例如备份盘没接上）；请用户处理后说“备份数据库”                 |

4. **处理受阻项**（只在第 2 节用户确认之后）：开着 Remote Control 的会话先用 `mcp__ccd_session_mgmt__set_remote_control` 断开；正在运行的会话用 `mcp__ccd_session_mgmt__stop_session` 停止；占用进程用 `Stop-Process -Id <PID>` 结束（只结束试运行列出、用户确认过的；不结束会话自己的 `claude.exe`，应用会马上重启它）。
   - **切走画面**（#119）：要归档的会话开在主窗口里时，打开调度会话（本会话）自己的链接，等约 3 秒，再用 `get_window_layout` 确认主窗口已经切走，然后归档。会话 ID 用 `get_window_layout` 返回的 `this_session.session_id`：

     ```powershell
     Start-Process 'claude://claude.ai/epitaxy/<调度会话的 ID>'
     ```

   - 没有切走，或者切走后仍然拒绝归档：不重试，不结束会话进程，这个编号停下来，把原因告诉用户，请用户在桌面上切换会话后重新运行 `/done <编号>`。
5. **归档会话**：用 `mcp__ccd_session_mgmt__archive_session` 归档工作目录是该工作树的会话，以及用户在第 2 节确认过的主目录里的专属会话，记下归档了哪些。归档后等会话进程退出再删（#16）：`list_sessions` 返回了 `pid` 的，运行 `Wait-Process -Id <pid> -Timeout 15 -ErrorAction SilentlyContinue`；没有 `pid` 时跳过。

然后在主目录一次运行所有编号：

```powershell
node scripts/workspace.mjs done <编号>... --since <第 1 节记下的提交号>
```

- 脚本对每个编号重新做一遍试运行的检查，通过才删除；一个编号失败不影响后面的编号，最后以退出码 1 结束。
- 检查通过后的顺序（#156）：解锁 → 用 Node 删 `.venv` 和 `node_modules` → `git worktree remove`（失败时短暂重试）→ 删分支 → 同步主目录 → 核对残留。上一次停在中间时，脚本接着做完，输出里写“接着上一次没做完的收尾”；第一次运行就出现这句话是缺陷，记进收集箱。
- 正常时最后一行是“收尾核对，没有残留：……”。输出“还有残留”时（退出码 1），按每一项后面写的办法处理，把原文转告用户。
- 正被这个工作树自己的程序加载、删不掉的 `.venv`、`node_modules` 里的文件，脚本移到主目录同级的回收目录 `.agl-trash\`，下次 `start`、`done` 时清空；其他位置的文件删不掉时只报告。
- 没有登记的工作树、也没有分支，目录里一个文件都没有时（上一次只剩空文件夹，试运行的 `emptyShell` 为 `true`，`pr` 为 `null`），脚本删掉空文件夹；里面有文件时照旧拒绝（#119）。
- 目录删不掉时（输出“目录没有删掉”并附原因），把原因转告用户，请用户关闭对应的终端或程序后重新运行 `/done <编号>`；不要自己删。
- 删除后，主目录位于 `main` 且没有改动时快进到最新的 `origin/main`；否则只提示。
- `--since`：写第 1 节 `git rev-parse HEAD` 打印出来的提交号本身，不写 PowerShell 变量（每条命令在新的 shell 里运行，变量传不过来）；值是空的或不是提交时，脚本什么都不删就拒绝。脚本比较 `git pull` 之前和最后的提交，`.claude/`、`scripts/`、`.githooks/` 有变化时输出“建议新开一个调度会话”。

工作树里的 `.work\`（截图原件和草稿）、`.venv` 被 `.gitignore` 忽略，不算未提交的改动，随工作树一起删除；截图已经上传到 Issue 和 PR，`.venv` 可以用 `uv sync` 重建。

## 4. 汇报

先数一次收集箱（所有编号处理完之后，只数一次）：

```powershell
gh issue view 117 --json state,comments --jq '.state, ([.comments[].body | splits("\r?\n") | select(startswith("- [ ]"))] | {open: (map(select(test("→ *观察[：:]") | not)) | length), watching: (map(select(test("→ *观察[：:]"))) | length)})'
```

第一行是 #117 的状态，不是 `OPEN` 时不提收集箱；`open` 是没处理的条数，`watching` 是回顾后写了 `→ 观察：…` 的条数（不算没处理）。命令失败时写“没查到”，不写 0。

所有编号合在一份汇报里：

- 每个编号：删除了哪个工作树和分支、收尾核对的结果（没有残留，或残留了什么）、PR 编号，共用时列出全部 Issue 和各自的状态；`接着上一次没做完的收尾`、移到回收目录的文件、落后于 PR 最新提交（转告：验收时工作树可能没有按 `docs/WORKFLOW.md` 第 4 节第 1 步同步）这些提示原样转告；没有收尾的编号和原因；
- 完成了哪些合并后的检查（PR 评论的链接）；
- 数据库备份的结果（第 3 节第 3 步的表）；
- **交给用户的清单**：所有 `[用户]` 条目，以及没有链接的 `[另开 Issue]` 条目；
- 归档、停止、断开了哪些会话，结束了哪些进程；还要用户自己关闭的；
- 里程碑：`milestoneOpen` 为 0 时提示这个里程碑的 Issue 已全部关闭，是否关闭由用户决定，**不要自行关闭**；
- 改进收集箱 #117：这次补了几条，没处理和观察中各几条。没处理的达到 8 条，或者这次收尾的 Issue 所在的里程碑 `milestoneOpen` 为 0 且还有没处理的，**提醒用户回顾**，写明是哪个条件；只提醒，不自己开始回顾；
- 主目录是否已同步，`git worktree list` 的现状；
- 脚本提示“建议新开一个调度会话”时，原样转告：这次合并改了流程工具，当前会话用的还是旧版本。
