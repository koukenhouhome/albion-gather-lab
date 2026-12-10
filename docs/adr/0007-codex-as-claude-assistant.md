# ADR 0007：Codex 作为 Claude Code 的助手参与开发，CLAUDE.md 是唯一的规则来源，仓库只放一行的 AGENTS.md 指针

- 状态：已接受
- 日期：2026-12-10
- 关联：Issue #2

## 背景

- 用户以 Claude Code 为主力开发工具，希望 Codex 当助手：由 Claude 启动 Codex、委派任务、验收成果，不为 Codex 单独维护说明文件。
- Codex 读取目录里的 `AGENTS.md`。没有这个文件时，按配置项 `project_doc_fallback_filenames` 找替代文件，这个配置默认为空。
- 委派机制本身（安装、插件或技能、沙箱参数）在各个项目里通用，放在用户的 dotfiles 里处理（koukenhouhome/dotfiles#8），不属于本仓库。
- 旧仓库用的是“AGENTS.md 为主、CLAUDE.md 引用它”的结构；Wakarito 只有 CLAUDE.md。

## 决定

1. **角色**：本仓库的开发由 Claude Code 主导，Claude 对每个改动负责。Codex 只作为 Claude 的助手，不单独承担 Issue。
2. **规则来源**：`CLAUDE.md` 是唯一的规则来源。根目录的 `AGENTS.md` 只有一行，指向 `CLAUDE.md`，不写规则，也不维护 Codex 专用的说明。
3. **边界**：
   - 委派给 Codex 的任务一律在沙箱里运行：只能修改工作树里的文件，不能联网。
   - 提交、推送、PR 和其他 GitHub 写操作，只由 Claude 执行。
   - Codex 不使用工作台的游戏输入工具和观察工具，不读写数据目录（`AGL_DATA_ROOT`）。
4. **验收**：Claude 验证之前，Codex 的产出只是待核实的材料。Claude 要读 diff、运行 `npm run verify`、对照验收标准，并在 PR 里写明哪些部分由 Codex 完成。
5. **分期**：先用 Codex 做跨模型审查，结果写进 PR 的“AI 审查”；证明有价值之后，再委派边界清楚、能用测试验收的实现任务。

## 备选方案

| 方案                                    | 优点                 | 缺点                                                      | 为什么没选                 |
| --------------------------------------- | -------------------- | --------------------------------------------------------- | -------------------------- |
| 不放 AGENTS.md，依赖回退配置            | 仓库里少一个文件     | 依赖每台机器上的 Codex 配置；配置没有生效时读不到任何规则 | 指针文件不依赖本机配置     |
| AGENTS.md 为主、CLAUDE.md 用 `@` 引用它 | 跨工具的通用做法     | 与 Wakarito 不一致，规则文件要改名迁移                    | 以 Claude Code 为主力      |
| 为 Codex 单独维护一份 AGENTS.md         | Codex 拿到专门的说明 | 两份规则会各自过时                                        | 用户不想维护第二份         |
| Codex 不参与                            | 最简单               | 失去跨模型审查                                            | 跨模型审查的收益高、风险低 |

## 后果

- 好处：
  - 不需要维护任何东西，Codex 和 Claude 读的是同一份规则。
  - 边界由沙箱强制，不依赖 Codex 自觉遵守。
- 代价和风险：
  - Codex 读到指针后，要自己去打开 `CLAUDE.md`。推测它会这样做，需要在 dotfiles#8 的小实验里核实。
  - `CLAUDE.md` 里写给 Claude 的内容（技能、钩子），Codex 用不上。
- 以后什么情况下应该重新考虑：
  - 小实验发现 Codex 不跟随指针时。
  - Codex 承担的工作明显变多，需要它直接接 Issue 时。
