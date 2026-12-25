---
name: pr
description: 按本仓库的 PR 模板完成自检、AI 审查并创建 PR（含用户验收清单）。用法：/pr [Issue 编号]
argument-hint: '[Issue 编号]'
disable-model-invocation: true
---

关联的 Issue：$ARGUMENTS（没写时从分支名推断，例如 `fix/12-stale-frame-drop` 对应 #12）

一个工作树有多个 Issue 时（#115），`<编号>` 写主编号，`workspace.mjs check` 的输出列出全部编号。

流程和约定以 `docs/WORKFLOW.md` 为准，本技能只说明操作步骤。不要合并 PR，合并由用户执行。

所有命令都在该 Issue 的工作树里运行（`<主目录>\.claude\worktrees\<编号>`，例如 `D:\src\albion-gather-lab\.claude\worktrees\12`；#156 之前建的在 `<主目录>-<编号>`）。

- 通常在这个 Issue 的专属会话里调用 `/pr`：这时当前目录就是工作树，命令不需要先 `cd`。
- 在主目录会话里调用时（不强制用专属会话），会话的工作目录不会自动跟着变，每条命令都先进入工作树目录。
- 两种情况下 `node scripts/workspace.mjs check <编号>` 都保留：它检查的是“现在确实在这个 Issue 的工作树和分支上”，不依赖会话是怎么开的。

## 1. 自检

1. 确认位置：运行 `node scripts/workspace.mjs check <编号>`。它只在“当前目录是该 Issue 的工作树、分支属于该 Issue”时成功；失败就停下来告诉用户，不要绕过。
   - **判定级别**（#95、#148，规则见 `docs/WORKFLOW.md` 第 2 节“验证分级”）：它比较的是已提交的内容：还有未提交的改动时先按第 2 节提交，再运行 `git fetch origin` 和 `npm run --silent scope`。输出是**最低**级别，和 Issue 预计的不同时以高的为准；内容比路径危险时再往上调。
     - `docs`（只改文档）：走本节末尾的**轻量通道**；
     - `light`（从简）：走本节末尾的**从简**；
     - `standard`（标准）、`full`（完整）：走下面的第 2–6 步和完整模板。用户明确要求时，“标准”可以按“从简”做，PR 里写“用户决定”；“完整”不能降，用户要求时说明原因，照常做。
2. **先合并最新的 `main`**（#98）：还有未提交的改动时先按第 2 节提交，然后：

   ```powershell
   git fetch origin
   git rev-list --count HEAD..origin/main   # 0: main has nothing new, skip the merge
   node scripts/workspace.mjs check <编号> && git merge --no-edit origin/main
   ```

   输出不是 0 时才合并。有冲突就在工作树里解决（解决后 `git add` 再 `git commit --no-edit`，同样先运行 `check`），冲突在建 PR 之前就能发现。合并带进了新提交时，停止点的审查和验证不再沿用（第 3 步），第 4–6 步在合并之后做，所以合并后不用另跑一次测试；验证到建 PR 只有几分钟，这期间 `main` 又有新提交时不再追，PR 建好后由严格模式的“Update branch”和 CI 处理（`docs/WORKFLOW.md` 第 4 节）。合并改了 `package-lock.json` 时先 `npm ci`，改了 `uv.lock` 时先 `uv sync`。
   - **`CLAUDE.md` 不随 PR 更新**（#98）：它的“现状”只是一张不常变的地图，功能细节写进模块自己的文档（`docs/modules/`、`docs/WORKBENCH.md`、模型卡、`docs/game/`）。本分支改了 `CLAUDE.md` 时（`git diff --name-only origin/main...HEAD -- CLAUDE.md` 有输出），在 PR 的“改动说明”里写明原因（例如加了新包、改了长期规则）。

3. **沿用停止点的审查和验证**（#109）：实现会话的停止点已经做过 `/code-review` → 修复并提交 → 这个级别的验证（`/start` 第 5 节）。同时满足下面三条时，第 4–6 步都跳过，“AI 审查”写停止点的发现和处理（注明“停止点审查，提交 `<短提交号>`”），“自动检查”写“沿用停止点的验证结果（提交 `<短提交号>`）”：
   - 审查和这个级别的验证都在本会话里做过、通过过（别的会话的结果不算：在别的会话里调用 `/pr` 时照常做第 4–6 步）；
   - 第 2 步没有合并（`main` 没有新提交）；
   - `git diff --name-only <验证通过时的提交>..HEAD` 没有输出，`git status --short` 也没有输出（汇报后没有改过文件）。

   有任何一条不满足，或者拿不准，就对新的改动做第 4–6 步。

4. 运行 `/code-review` 审查改动（沿用不成立时只审查停止点之后的新改动，用 `git diff <验证通过时的提交>..HEAD`；合并带进了新提交或没有停止点结果时审查整个分支），记录“发现了什么、怎么处理的”。
5. 修复审查发现的问题，按第 2 节提交。先审查、后验证（#102）：审查有发现时验证也只跑一次，不用修完再重跑。
6. 验证，全部通过后再继续；失败就先修复、提交，再重跑：
   - **标准**：`npm run verify:static`（钩子、格式、工作流、ruff、pyright、import-linter）、改到的包的 pytest（`uv run --locked pytest packages/<包> -m "not slow" --ignore-glob="*_real.py"`）、改了脚本、模板或本技能时加 `npm test`；全套 pytest 留给 CI。
   - **完整**：`npm run verify`（上面的全部，加全套 pytest），再加 E2E：像用户一样真实运行一遍，不需要游戏的由 Claude 代跑。
   - **两级都要**：最后运行 `npm run test:real`（真实画面测试，约 2 分钟，CI 上全部跳过）。不要和 `verify` 同时跑：`verify` 里的 `uv sync` 会卸掉它要的依赖组；整台机器同一时间只跑一个。什么时候可以写“不适用”、失败和本次改动无关时怎么办，见 `docs/WORKFLOW.md`。
   - **只改 Markdown**（#108 并入 #109）：本会话里这个级别的验证通过过，并且 `git diff --name-only <验证通过时的提交>..HEAD` 列出的文件全部是 `.md`、都不在 `docs/models/` 下（第 2 步合并过时，合并带进的文件也会出现在这份列表里，同样要满足），运行 `npm run verify:docs && npm test` 代替。理由：pytest 只读 `docs/models/` 的模型卡（`tests/test_asset_manifest.py`），`npm test` 读 PR 模板和本技能（`scripts/check-pr.test.mjs`）。有其他文件、`docs/models/` 下的文件，或者拿不准时，照这个级别重跑。
   - 写进 PR 的“自动检查”：验证通过时的提交号、之后改了哪些文件、跑了什么命令和结果。

**轻量通道**（只改文档，`docs/WORKFLOW.md` 第 2 节“轻量通道”）：第 2 步照做，第 3–6 步换成下面两步，第 3 节（收集证据）跳过，第 4 节只写轻量正文。

- 运行 `npm run verify:docs`（钩子检查、Prettier、actionlint、Markdown 里 Python 代码块的格式），通过后再继续。
- **交叉引用检查**：列出改动的条目（ADR 编号和标题、小节标题、文件名、验收标准编号、术语），逐个用 `git grep -n "<词>"` 查其他文档、技能和 `CLAUDE.md` 里的引用，确认没有失效、没有说法矛盾，需要时一起改。记下查了哪些词、在哪里找到、怎么处理。

**从简**（`docs/WORKFLOW.md` 第 2 节“验证分级”）：第 2 步照做，第 3–6 步换成：运行 `npm run verify:static` 和改动碰到的测试文件，不跑 `/code-review`；改了 `*_real.py`，或者是用户从“标准”降下来、又碰到 `packages/` 或 `assets/` 的，仍然跑 `npm run test:real`。界面有变化时仍按第 3 节截图；第 4 节写短正文。

## 2. 提交

位置检查和提交写在同一条命令里。别的会话或用户可能在上一次检查之后动过目录，所以每次都重新检查：

```powershell
git status --short   # look for files that should not be committed
node scripts/workspace.mjs check <编号> && git add -A && git commit -F <提交信息文件>
```

- 提交信息：英文约定式提交，结尾按全局指令和会话的要求写尾注（`Machine:` 行放在 `Co-Authored-By:` 之前）。信息文件放在 `.work/drafts/`（例如 `.work/drafts/commit-msg.txt`），不会被 `git add -A` 带进提交。
- 提交信息里不写 `Closes #编号`、`Fixes #编号`：带关闭关键字的提交一进入默认分支就会关闭 Issue。关闭关键字只写在 PR 正文里。
- 在 `main` 上提交会被 Git 钩子拒绝。被拒绝说明位置错了，不要用 `--no-verify`。

## 3. 收集证据（Wakarito ADR 0032）

证据直接写进 PR 正文，截图用 `gh --attach` 上传；不做本地报告，不让用户拖图。素材都在工作树里被忽略的 `.work\`：截图原件在 `.work\evidence\before\`、`.work\evidence\after\`，PR 正文、提交信息、评论的草稿在 `.work\drafts\`。

**用工作台截图**（用法见 `docs/WORKBENCH.md`）：

- 变化在游戏画面上看得见时：调用 MCP 工具 `screenshot`，加上 `save_as`，把返回的 `saved_path` 复制成 `.work\evidence\after\<场景>.png`；“修改前”那张在改代码之前已经放进 `.work\evidence\before\`（文件名相同）。再按下面的第 1、2 步生成片段；
- 工作台或游戏没有运行时，请用户启动；用户提供的截图同样可以用；
- 没有可见变化，或者确实截不到时，“前后对比”写 `无（原因：……）`，不要编造截图，也不要用别的办法凑。

1. **生成“前后对比”片段**：`node scripts/evidence-md.mjs compare <场景>... > .work/drafts/compare.md`。每个场景一个 `#### 对比 N`，修改前在上、修改后在下（上下排列比表格里并排更好读）；缺一边的写“无（原因）”。把全角括号里的占位换成：每边一句说明、图片的说明文字、对应的验收标准编号。gh 的 `--attach` 参数打印在标准错误输出里。
2. **截图方式**写在“前后对比”第一行：工作台截屏 / 用户提供 / 录像帧，提交号，内容来源（哪局游戏、哪个场景）。
3. **数字要实测**：延迟、帧率、准确率、尺寸这类数字要么测量，要么写明“未测”。感知类的结论不要凭几张截图宣布成功（要有数据集和指标，见 `CLAUDE.md` 的工程规则）。
4. **内容规则**：游戏截图可以直接贴，不需要遮挡（ADR 0002）；但不能含密钥、令牌和账号信息。本机绝对路径可以写在文字里（例如用户验收命令里的工作树目录），程序代码、配置和数据清单里不写死（ADR 0008）。模型权重、数据集和录像不进仓库，也不当附件贴出整份（ADR 0006）。

## 4. 写 PR

1. **读取 `.github/pull_request_template.md`**，保留全部 `##`、`###` 小节和顺序，删除 HTML 注释。草稿写到 `.work/drafts/pr-body.md`（UTF-8）。
2. **标题**：英文约定式提交 + 全角括号里的中文说明，类型与（主）Issue 前缀对应（【功能】feat、【缺陷】fix、【文档】docs、【重构】refactor、【测试】test、【维护】chore/build/ci）。括号里的范围用模块名：`contracts`、`io`、`agent`、`workbench`、`data`，流程类用 `process`，例如 `chore(process): port workflow tooling（移植开发流程工具）`。
3. **关联 Issue**：`Closes #<编号>`。有多个 Issue 时每个单独一行（写成 `Closes #80, #79` 时 GitHub 只关闭第一个，`check-pr.mjs format` 会拒绝）。创建前核对这些编号和 `workspace.mjs check` 列出的一致；中途拆出去的 Issue 先从清单里去掉（`docs/WORKFLOW.md` 第 2 节）。
4. **改动说明**：改了什么、为什么；方案的选择链接到 Issue 的“决定”，不重复。最后单独一行 `验证级别：标准（理由）`（只改文档、从简、标准、完整）；用户降级时写 `验证级别：从简（用户决定：……）`。`check-pr.mjs format` 按 `PR_SCOPE` 检查它不低于最低级别。
5. **验证与证据**：四个 `###` 小节都要有内容，没有时写“无（原因）”（`check-pr.mjs format` 会检查）。
   - `### 自动检查`：验证命令的结果和测试数量的变化（例如“812 → 830”）、新增或修改的测试；安全相关时写反向检查的结果。“标准”和“完整”要写 `真实画面测试：通过几个、跳过几个和原因`，“完整”还要写 `E2E：步骤和结果`；不适用时写原因。第 1 节第 3 步沿用时，写沿用的是哪个提交的结果；第 6 步用了“只改 Markdown”时，写验证通过的提交号、之后改了哪些文件、跑了什么。
   - `### AI 审查`：`/code-review` 的发现和处理，每条写“已修复”或“不修改（原因）”。
   - `### 前后对比`：第 3 节生成的片段。没有可见变化，或没有截图时写“无（原因）”。
   - `### 验收标准对照`：表格 `| 标准 | 证据 |`，Issue 的每条验收标准一行，证据写对比项、测试名或文档改动；没有自动证据的写“由用户验收第 N 项确认”。**创建前逐条核对**：每条标准都有一行、每行都有证据。有多个 Issue 时按 Issue 分组，每组一个 `#### #<编号>` 小标题和一张表。
6. **用户验收**：有界面或行为变化时，根据 Issue 的“验收标准”逐条写成复选框，每一步写清“操作 → 预期”。有前后对比时第 1 项是 `- [ ] 1. 阅读：前后对比和验收标准对照 → 预期：……（标准 N）`，准备从第 2 项开始。开头和结尾使用下面的命令（替换尖括号里的内容：`<工作树目录>` 写这个工作树的真实绝对路径，复制就能运行（ADR 0008），`<编号>` 是 Issue 编号）。没有界面或行为变化时写“无（原因）”。

   编号规则（详见 `docs/WORKFLOW.md` 第 3 节；`check-pr.mjs format` 会检查是否从 1 开始连续）：
   - 每个复选框以“N. ”开头，从 1 开始连续编号，准备、启动、清理也编号；编号后面写类别，不再写“操作 1”这类第二套编号；
   - 操作和阅读类条目末尾注明对应的验收标准，例如“（标准 2）”，有多个 Issue 时写“（#80 标准 2）”；Issue 的验收标准还没有编号时，先用 `/issue` 补上；
   - 复验时在末尾接着往后编，例如 `- [ ] 15. 复验：重做第 10 项 → 预期：……`，不改已有编号；
   - 复选框下面不嵌套复选框，多个预期用普通列表。

   ````markdown
   - [ ] 1. 准备（终端 A）：打开两个 PowerShell 7 窗口，下面叫“终端 A（运行程序）”和“终端 B（其他命令）”。PR 页面显示分支落后于 main（出现“Update branch”按钮）时，先点“Update branch”，等 CI 通过后再验收（规则集要求分支是最新的，不点就不能合并）。然后在终端 A 运行下面的命令：确认 `git status --short` 没有输出（没有未提交的改动）；点过“Update branch”时运行 `git pull --ff-only`，输出里有 `package-lock.json` 时再运行 `npm ci`，有 `uv.lock` 时再运行 `uv sync`；最后一条显示的提交号与本 PR 的最新提交一致
     ```powershell
     Set-Location <工作树目录>
     git status --short
     git pull --ff-only   # only after "Update branch"
     git log -1 --format='%h %s'
     ```
   - [ ] 2. 启动（终端 A）：用隔离的数据目录启动，程序开始运行
     ```powershell
     Set-Location <工作树目录>
     $env:AGL_DATA_ROOT = Join-Path $env:TEMP 'agl-accept-<编号>'
     New-Item -ItemType Directory -Force $env:AGL_DATA_ROOT | Out-Null
     uv run <启动命令>
     ```
   - [ ] 3. 操作：…… → 预期：……（标准 1）
   - [ ] 4. 操作（终端 B）：程序保持运行，查看数据目录 → 预期：……（标准 2）
     ```powershell
     Get-ChildItem (Join-Path $env:TEMP 'agl-accept-<编号>')
     ```
   - [ ] 5. 清理（终端 A）：停止程序（Ctrl+C），等终端 A 回到提示符后运行
     ```powershell
     Remove-Item -Recurse -Force (Join-Path $env:TEMP 'agl-accept-<编号>') -ErrorAction SilentlyContinue
     Remove-Item Env:AGL_DATA_ROOT -ErrorAction SilentlyContinue
     ```
   ````

   **终端和代码块**（Wakarito #126）：用户一次复制一个代码块，可能贴进另一个窗口，也记不住前面设过什么，所以每一块都要自给自足（`scripts/check-pr.test.mjs` 会用上面的示例检查这条规则）：
   - **给终端起名**：只用一个窗口时不写终端。程序运行时还要输入命令（查看文件、生成测试文件）时用两个窗口，叫“终端 A（运行程序）”和“终端 B（其他命令）”，在第一个带代码块的“准备”里说明打开两个窗口；之后每个带代码块的步骤在类别后注明“（终端 A）”或“（终端 B）”。
   - **按顺序做到这一步、复制到写明的终端里就能运行**：需要工作树目录的块以 `Set-Location <工作树目录>` 开头（新窗口默认在用户目录）。
   - **不读取别的步骤设置的环境变量**：路径直接写出来，例如 `Join-Path $env:TEMP 'agl-accept-<编号>'`，不写 `$env:AGL_DATA_ROOT`；终端 B 和清理都一样。
   - **每个“启动”块把这次需要的环境变量全部设置一遍**（数据目录等），不需要的用 `Remove-Item Env:<名字> -ErrorAction SilentlyContinue` 去掉；换数据目录重启时也写完整的启动块，不写“同上，只改目录”。
   - **机器检查**：`check-pr.mjs format` 发现“用户验收”的代码块读取 `$env:AGL_*`、却没有在同一块里赋值时报错。漏写 `Set-Location`、读取其他变量的情况查不出来，要靠第 5 节的试跑发现。

   验收在工作树里进行，所以清单里没有 `git switch`，也不需要 `npm ci`、`uv sync`：依赖在 `/start` 时已经装好，PR 改了依赖时由 Claude 在提交前重新安装。工作树在合并后由 `/done` 删除，“清理”里不删。清单里提到 `/done`、`/pr` 这类斜杠命令时，写明“在 Claude 的对话框里输入”，它们不是 PowerShell 命令。

   “启动”里的数据目录：
   - `AGL_DATA_ROOT` 指向模型权重、数据集和录像所在的数据目录（ADR 0006）。验收用隔离的临时目录，不指向用户真实的数据目录，避免验收步骤写坏真实数据；需要真实权重的验收，在步骤里写明让用户自己把 `AGL_DATA_ROOT` 指向哪里，并在“未验证”里注明。
   - 需要游戏画面的验收，写明游戏窗口模式、分辨率和停在哪个场景；涉及游戏输入的步骤必须遵守 ADR 0004 的安全限制，这些限制没有全部实现并通过测试之前，不写会发送输入的验收步骤。
   - 写验收清单前，先看同一领域上一个已合并 PR 的验收清单，沿用已经验证过的步骤。

7. **风险与后续**：三个 `###` 小节，没有内容时写“无（原因）”。
   - `### 未验证`：没有测到的情况和原因；用户验收里没有试跑的步骤（第 5 节），写明是哪几项、为什么没有试跑（例如“第 2、7 项启动程序，第 3～6 项是游戏里的操作”）。
   - `### 决定记录`（#13）：这次需要用户决定的事，表格 `| 事项 | 推荐和理由 | 决定 | 跟进 |`；“跟进”写 Issue 链接、“本 PR 修复（复验第 N 项）”或“无”。创建前发现的先用选项问用户（推荐项排第一，写理由和业界常规做法），再写进来。没有时写“无（创建时没有需要用户决定的事）”。分类和规则见 `docs/WORKFLOW.md` 第 3 节“PR 里的决定”。
   - `### 后续`：新发现的问题（另开 Issue 并链接）、合并后要做的检查（`/done` 会照着做）。
8. **本地自查格式**：把标题和正文放进环境变量 `PR_TITLE`、`PR_BODY`，把 `npm run --silent scope` 的输出放进 `PR_SCOPE`（CI 用同一个脚本设置同一个变量；不设置时按 `full` 检查），运行 `node scripts/check-pr.mjs format`，通过后再创建。

**轻量正文**（第 1 节判定为 `docs` 时）：只写三节，不保留模板的其他小节；标题照常（类型通常是 `docs`）。

```markdown
## 关联 Issue

Closes #<编号>

## 改动说明

改了什么、为什么；方案链接到 Issue 的“决定”。

## 验证（轻量通道）

- `npm run verify:docs`：通过。
- 交叉引用：`<词>` → 在 `<文件>` 找到 N 处，已同步 / 不需要改（原因）；……
- 验收标准：1 → `<文件>` 第 N 节；……
```

`check-pr.mjs format` 要求这一节写出 `verify:docs` 和“交叉引用”。用户读过 PR 再合并，不写验收清单。

**短正文**（“从简”级）：同样只写三节，不写验收清单；有截图时放在最后一节。

```markdown
## 关联 Issue

Closes #<编号>

## 改动说明

改了什么、为什么；方案链接到 Issue 的“决定”。

验证级别：从简（理由）

## 验证（从简）

- `npm run verify:static`：通过。
- 测试：<命令> → N 个通过。
- 验收标准：1 → <证据>；……
```

## 5. 推送并创建

推送时写明分支名，不写 `HEAD`（`HEAD` 是“当前所在的分支”，位置错了就会推到别的分支）：

```powershell
gh api user --jq .login   # must equal the CLAUDE_GH_USER variable, otherwise stop and tell the user
node scripts/workspace.mjs check <编号> && git push -u origin <分支名>
```

**创建前试跑用户验收的代码块**（Wakarito #126）：推送之后、创建之前（“准备”里的 `git pull --ff-only` 要有上游分支），把不需要游戏或界面操作的代码块（准备、查看文件、生成测试文件、清理）按清单顺序逐块试跑。每一块存成 `.work/drafts/trial/<项号>.ps1`，各用一个新进程运行：

```powershell
pwsh -NoProfile -File .work/drafts/trial/<项号>.ps1
```

- 每一块用一个新进程，比真实情况更严：真实的终端 A 会保留前面步骤设置的东西，新进程什么都没有，所以能在新进程里跑通的块，在哪个窗口都能跑。新进程仍然继承用户级的环境变量，用户的新窗口也一样。
- 看完整输出，不只看退出码：`Get-ChildItem` 找不到路径这类非终止错误，退出码仍然是 0。出现报错、变量是空的、路径不对都算失败，改清单后重跑。读取程序产生的文件的块这时会报“找不到路径”，这是预期的；确认报错里显示的是写出来的完整路径，而不是空变量造成的错误。
- 不试跑：启动程序（`uv run …`）、打开窗口的命令（`notepad` 等）和游戏里的操作。这些步骤写进“未验证”（第 4 节第 7 步）。试跑发现问题时先改草稿 `.work/drafts/pr-body.md`，重新运行 `check-pr.mjs format`，再创建。
- 没有 `pwsh` 的机器上不能试跑：把这些块也写进“未验证”，注明没有 `pwsh`，未试跑。不为了试跑改用别的 shell 改写清单。

```powershell
Push-Location .work/drafts   # gh resolves the image paths in the body from the body file's folder
gh pr create --base main --head <分支名> --title "<标题>" --body-file pr-body.md --attach '../evidence/before/<场景>.png' --attach '../evidence/after/<场景>.png'
Pop-Location
```

- 没有截图时去掉 `--attach`。`--attach` 的参数用 `evidence-md.mjs compare` 打印的那一行。正文里引用了的图片原地换成 `https://github.com/user-attachments/assets/<id>`，没引用的追加在正文末尾（说明漏写了引用，要补上）。
- **让图片点击能打开原图**：取回正文，包成 `[![说明](地址)](地址)` 再写回（编辑正文不触发 CI）：

  ```powershell
  $pr = gh pr view <分支名> --json number,body | ConvertFrom-Json
  [IO.File]::WriteAllText((Resolve-Path .work/drafts/pr-body.md), $pr.body)
  node scripts/evidence-md.mjs link .work/drafts/pr-body.md
  gh pr edit $pr.number --body-file .work/drafts/pr-body.md
  ```

  然后打开 PR 页面看一遍图片是否都显示。

推送到 `main` 会被 Git 钩子拒绝；不要用 `--no-verify`，也不要强制推送到 `main`。

只有用户调用 `/pr` 才推送并创建 PR；用户说“开始处理”时，做到这个级别的验证通过并汇报为止。创建后先收集改进建议（下一段），再告诉用户：PR 链接、CI 状态、工作树目录、收集箱记了几条。CI 只在推送新提交时运行（Wakarito ADR 0031）：勾选验收项、编辑正文和合并都不触发。验收框可以不勾：不影响检查是否全绿，也不是合并或收尾的条件（#115），不要因此提醒用户。

**收集改进建议**（#118，完整 PR 和轻量 PR 都做；分工见 `docs/WORKFLOW.md` 第 3 节“改进收集箱”）：专属会话在 `/done` 时会被归档，实现过程中的发现要现在写下来。

1. 运行 `gh issue view 117 --json state,body,comments`，格式以 #117 正文的“写什么”为准。#117 已经关闭时跳过。
2. 回看这次的实现过程（不顺的步骤、走过的弯路、规则和实际不一致的地方），只挑真实发生过、写得出链接或数据、还不确定值不值得做的，最多 3 条。已经写进本 PR 的“后续”“决定记录”或已经建了 Issue 的不写。#117 里已有同类的，在新的一条里链接旧的那条，注明第二次出现。
3. **没有就不写**，不为了凑数写“可以更好”这类空话。有的话写到 `.work/drafts/inbox.md`，用 `gh issue comment 117 --body-file .work/drafts/inbox.md` 发一条评论。评论第一行写标记 `<!-- inbox: pr <PR 编号> -->`，第二行写来自哪个 PR；已经有同一个标记的评论时不再发。

PR 创建后到用户验收结束前，不要改动这个工作树里的文件：用户正在这个目录里验收。

**创建后发现需要用户决定的事**（#13，规则见 `docs/WORKFLOW.md` 第 3 节“PR 里的决定”）：

1. 先分类：阻塞（本 PR 修）、后续（另开 Issue）、仅确认。用选项问用户，每个问题单独能看懂，推荐项排第一并写理由。
2. 用户回答后，取回正文写到 `.work/drafts/pr-body.md`，在 `### 决定记录` 的表格里加一行（第一次有内容时替换掉“无（……）”）；本地运行 `node scripts/check-pr.mjs format`，再 `gh pr edit <编号> --body-file .work/drafts/pr-body.md`（编辑正文不触发 CI）。
3. 发一条简短评论留痕，例如“已记录决定：……，跟进 #N”。
4. 选“后续”的，用 `/issue` 另开 Issue，在它的“决定”里链接回本 PR，再把链接填进“跟进”。选“阻塞”的，按下面的“修复成批推送”处理。
5. 这些步骤只改 `.work/drafts/` 里的草稿，不改工作树里被跟踪的文件。

**修复成批推送**：每推送一次，CI 就完整运行一次，所以验收中的修复攒在一起推送。

1. 用户发现某一项不符时，先把整张清单做完，把所有失败项写进 PR 评论（“第 N 项失败：现象……”）再交给 Claude；只有某一项挡住了后面所有步骤时才提前交。
2. Claude 读完全部失败项，修复前先在工作树里运行 `git pull --ff-only`（用户可能点过“Update branch”而没有提；没有新提交时它什么也不做），再一次修好。
3. 先改 PR 正文：在清单末尾为每个失败项追加复验条目，接着往后编号；本地运行 `node scripts/check-pr.mjs format` 确认编号。以后改 PR 标题时也一样先在本地检查：标题会成为 `main` 上的提交信息，推送之后才改的标题，CI 要等下一次推送才检查。编辑正文不触发 CI，所以要在推送之前改，推送触发的那次运行才会检查新正文。
4. 一次提交、一次推送（命令同上），然后告诉用户复验从第几项开始。
5. 修复改变了画面、并且有新的截图（工作台截的，或用户提供的）时，把有变化的截图放进 `.work\evidence\after\`（覆盖旧文件），用 `evidence-md.mjs compare` 生成片段，写成一条“复验对比”评论，用 `gh pr comment <编号> --body-file <草稿> --attach …` 贴出（同样在草稿所在目录运行），清单末尾的复验条目指向这条评论。PR 正文里原来的对比不改：它记录的是当时验收的版本。

合并后的收尾用 `/done <编号>`，在主目录会话里调用（一个会话不能删除自己所在的目录）。
