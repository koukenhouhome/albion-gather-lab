import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, it } from 'node:test';
import {
  LIGHT_SECTION,
  SECTIONS,
  SIMPLE_SECTION,
  SUBSECTIONS,
  checkEnvReads,
  checkFormat,
  checkNumbering,
  escapeCommandData,
  parseSections,
  parseSubsections,
} from './check-pr.mjs';

/** node:test has no `it.each`; this adds a table form (rows spread, %s and %j in titles). */
function each(table) {
  return (name, fn) => {
    for (const row of table) {
      const args = Array.isArray(row) ? row : [row];
      let i = 0;
      const title = name.replace(/%[sj]/g, (m) => {
        const value = args[i++];
        return m === '%j' ? JSON.stringify(value) : String(value);
      });
      it(title, () => fn(...args));
    }
  };
}

/**
 * Asserts one reported problem per expected fragment, in order.
 * @param {string[]} actual
 * @param {string[]} fragments
 */
function assertProblems(actual, fragments) {
  assert.strictEqual(actual.length, fragments.length);
  fragments.forEach((fragment, index) => assert.ok(actual[index].includes(fragment)));
}

const SCRIPT = fileURLToPath(new URL('./check-pr.mjs', import.meta.url));

const template = readFileSync(
  new URL('../.github/pull_request_template.md', import.meta.url),
  'utf8',
);
const TITLE = 'chore(process): port workflow tooling（移植流程工具）';

const EVIDENCE = [
  '### 自动检查',
  'verify 通过，单元测试 812 → 815。真实画面测试：全部通过。E2E：不适用（没有界面）。',
  '### AI 审查',
  '/code-review 没有发现问题。',
  '### 前后对比',
  '截图方式：真实窗口（开发构建、模型替身）。',
  '#### 对比 1：弹窗（标准 1）',
  '修改前：……',
  '### 验收标准对照',
  '| 标准 | 证据 |',
  '|---|---|',
  '| 1 | 对比 1 |',
].join('\n');
const RISKS = [
  '### 未验证',
  '无（只改了一个函数）',
  '### 决定记录',
  '无（创建时和验收中都没有需要用户决定的事）',
  '### 后续',
  '无（没有发现新问题）',
].join('\n');

function body({
  acceptance = '- [x] 1. 启动：窗口出现',
  evidence = EVIDENCE,
  risks = RISKS,
  level = '验证级别：完整（改了流程脚本）',
} = {}) {
  return [
    '## 关联 Issue',
    'Closes #12',
    '## 改动说明',
    '修正了捕获顺序。',
    level,
    '## 验证与证据',
    evidence,
    '## 用户验收',
    acceptance,
    '## 风险与后续',
    risks,
  ].join('\n');
}

describe('PR template', () => {
  it('has exactly the sections the checker expects', () => {
    assert.deepStrictEqual([...parseSections(template).keys()], Object.values(SECTIONS));
  });

  it('is rejected until it is filled in', () => {
    assert.notDeepStrictEqual(checkFormat({ title: TITLE, body: template }), []);
  });

  it('numbers its acceptance example the way the checker expects', () => {
    assert.strictEqual(
      checkNumbering(parseSections(template).get(SECTIONS.acceptance) ?? ''),
      undefined,
    );
  });

  it('has exactly the subsections the checker expects, in order', () => {
    const sections = parseSections(template);
    for (const [parent, names] of Object.entries(SUBSECTIONS)) {
      assert.deepStrictEqual([...parseSubsections(sections.get(parent) ?? '').keys()], names);
    }
  });

  it('reports every empty subsection of the unfilled template', () => {
    const problems = checkFormat({ title: TITLE, body: template });
    for (const name of Object.values(SUBSECTIONS).flat()) {
      assert.ok(problems.includes(`小节“${name}”为空；没有内容时写“无（原因）”`));
    }
  });
});

describe('subsections', () => {
  it('keeps #### headings inside their ### subsection', () => {
    const subsections = parseSubsections('intro\n### 前后对比\n#### 对比 1\n图\n### 后续\n无（x）');
    assert.deepStrictEqual([...subsections.keys()], ['前后对比', '后续']);
    assert.strictEqual(subsections.get('前后对比'), '#### 对比 1\n图');
  });

  each([
    ['自动检查', SECTIONS.evidence],
    ['AI 审查', SECTIONS.evidence],
    ['前后对比', SECTIONS.evidence],
    ['验收标准对照', SECTIONS.evidence],
    ['未验证', SECTIONS.risks],
    ['决定记录', SECTIONS.risks],
    ['后续', SECTIONS.risks],
  ])('rejects a PR without “### %s”', (name, parent) => {
    const evidence = parent === SECTIONS.evidence ? EVIDENCE.replace(`### ${name}`, '') : EVIDENCE;
    const risks = parent === SECTIONS.risks ? RISKS.replace(`### ${name}`, '') : RISKS;
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ evidence, risks }) }), [
      `“## ${parent}”下缺少小节“### ${name}”`,
    ]);
  });

  it('ignores headings quoted inside a fenced code block', () => {
    const risks = RISKS.replace(
      '无（没有发现新问题）',
      '模板片段：\n```markdown\n### 未验证\n## 用户验收\n```',
    );
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ risks }) }), []);
    const sub = parseSubsections(parseSections(body({ risks })).get(SECTIONS.risks) ?? '');
    assert.strictEqual(sub.get('未验证'), '无（只改了一个函数）');
  });

  it('rejects an empty subsection', () => {
    const evidence = EVIDENCE.replace('/code-review 没有发现问题。', '');
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ evidence }) }), [
      '小节“AI 审查”为空；没有内容时写“无（原因）”',
    ]);
  });

  it('rejects a subsection that only holds an HTML comment', () => {
    const evidence = EVIDENCE.replace(
      '/code-review 没有发现问题。',
      '<!-- /code-review 的发现 -->',
    );
    assert.strictEqual(checkFormat({ title: TITLE, body: body({ evidence }) }).length, 1);
  });

  it('requires a reason when a subsection says 无', () => {
    const risks = RISKS.replace('无（只改了一个函数）', '无');
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ risks }) }), [
      '小节“未验证”写“无”时要附原因，例如：无（纯文档改动）',
    ]);
  });

  it('rejects an empty decision record, and 无 without a reason (#13)', () => {
    const empty = RISKS.replace('无（创建时和验收中都没有需要用户决定的事）', '');
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ risks: empty }) }), [
      '小节“决定记录”为空；没有内容时写“无（原因）”',
    ]);
    const bare = RISKS.replace('无（创建时和验收中都没有需要用户决定的事）', '无');
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ risks: bare }) }), [
      '小节“决定记录”写“无”时要附原因，例如：无（纯文档改动）',
    ]);
  });

  it('accepts a decision record written as a table (#13)', () => {
    const table = [
      '| 事项 | 推荐和理由 | 决定 | 跟进 |',
      '| --- | --- | --- | --- |',
      '| 是否保留旧参数 | 保留：避免破坏脚本 | 保留 | #120 |',
    ].join('\n');
    const risks = RISKS.replace('无（创建时和验收中都没有需要用户决定的事）', table);
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ risks }) }), []);
  });

  it('accepts 无（原因） for the comparison when nothing is visible', () => {
    const evidence = EVIDENCE.replace(
      /### 前后对比[\s\S]*?(?=### 验收标准对照)/,
      '### 前后对比\n无（只改了文档）\n',
    );
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ evidence }) }), []);
  });

  it('no longer accepts a bare 无（原因） for the whole risks section', () => {
    const problems = checkFormat({ title: TITLE, body: body({ risks: '无（只改了一个函数）' }) });
    assert.deepStrictEqual(problems, [
      '“## 风险与后续”下缺少小节“### 未验证”',
      '“## 风险与后续”下缺少小节“### 决定记录”',
      '“## 风险与后续”下缺少小节“### 后续”',
    ]);
  });
});

describe('checkFormat', () => {
  it('accepts a complete PR', () => {
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body() }), []);
  });

  each([
    'fix: no chinese summary',
    'Fix(process): capitalised type（修复）',
    'feature(process): unknown type（功能）',
    'fix(process):missing space（修复）',
    'fix(process): half-width parentheses (修复)',
  ])('rejects the title %s', (title) => {
    assert.strictEqual(checkFormat({ title, body: body() }).length, 1);
  });

  it('requires a closing keyword', () => {
    const problems = checkFormat({ title: TITLE, body: body().replace('Closes #12', '#12') });
    assert.deepStrictEqual(problems, ['“关联 Issue”需要写成 Closes #编号']);
  });

  for (const text of [
    'Closes #80, #79',
    'Closes #80、#79',
    'Closes #80 #79',
    'Closes #80 and #79',
    'Closes #80（主 Issue），#79',
    'Closes #80,\n#79',
    'Closes #80\nCloses #81, #79',
  ]) {
    it(`rejects an issue without its own keyword: ${JSON.stringify(text)} (#115 标准 5)`, () => {
      const problems = checkFormat({ title: TITLE, body: body().replace('Closes #12', text) });
      assert.strictEqual(problems.length, 1);
      assert.match(problems[0], /#79 前面没有关键字/);
      const light = checkFormat({
        title: TITLE,
        body: LIGHT.replace('Closes #86', text),
        scope: 'docs',
      });
      assert.deepStrictEqual(light, problems);
    });
  }

  for (const text of [
    'Closes #80\nCloses #79',
    'Closes #80, closes #79',
    'Closes #80\n\n相关：#79、#78',
    'Closes #80。#79 另外处理',
    'Closes #80\n#79 只是提到',
  ]) {
    it(`accepts ${JSON.stringify(text)} (#115 标准 5)`, () => {
      const problems = checkFormat({ title: TITLE, body: body().replace('Closes #12', text) });
      assert.deepStrictEqual(problems, []);
    });
  }

  it('requires a reason when an optional section says 无', () => {
    assert.strictEqual(checkFormat({ title: TITLE, body: body({ acceptance: '无' }) }).length, 1);
    assert.deepStrictEqual(
      checkFormat({ title: TITLE, body: body({ acceptance: '无(半角括号也可以)' }) }),
      [],
    );
  });

  it('accepts acceptance boxes numbered 1, 2, 3 with code blocks and plain lists between them', () => {
    const acceptance = [
      '- [ ] 1. 准备：运行',
      '  ```powershell',
      '  git log -1',
      '  ```',
      '- [x] 2. 操作：按快捷键 → 预期：',
      '  - 弹窗出现',
      '- [X] 3. 清理：关闭窗口',
    ].join('\n');
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ acceptance }) }), []);
  });

  it('does not number-check an acceptance section that says 无 with a reason', () => {
    assert.deepStrictEqual(
      checkFormat({ title: TITLE, body: body({ acceptance: '无（纯文档改动）' }) }),
      [],
    );
  });

  each([
    ['no number', '- [x] 启动：窗口出现', '1'],
    ['starts at 2', '- [x] 2. 启动', '1'],
    ['a gap', '- [x] 1. 准备\n- [x] 3. 启动', '2'],
    ['a duplicate', '- [x] 1. 准备\n- [x] 1. 启动', '2'],
    ['the old 操作 N label', '- [x] 1. 准备\n- [x] 操作 1：按快捷键', '2'],
    ['a leading zero', '- [x] 01. 准备', '1'],
    ['a nested box', '- [x] 1. 操作\n  - [x] 预期：弹窗出现', '2'],
  ])('rejects acceptance boxes with %s', (_case, acceptance, position) => {
    const problems = checkFormat({ title: TITLE, body: body({ acceptance }) });
    assert.strictEqual(problems.length, 1);
    assert.ok(problems[0].includes('从 1 开始连续编号'));
    assert.ok(problems[0].includes(`第 ${position} 个复选框应以“${position}. ”开头`));
  });

  it('ignores headings inside HTML comments', () => {
    const commented = body().replace('## 风险与后续', '<!--\n## 风险与后续\n-->');
    assert.ok(checkFormat({ title: TITLE, body: commented }).includes('缺少小节“## 风险与后续”'));
  });
});

const LIGHT = [
  '## 关联 Issue',
  'Closes #86',
  '## 改动说明',
  '把 #86 的决定写进 ADR 0013。',
  `## ${LIGHT_SECTION}`,
  'npm run verify:docs 通过；交叉引用：grep “完成条件” 只有 ADR README 引用，已同步。',
].join('\n');

describe('light track for docs-only PRs (Issue #95, criterion 4)', () => {
  it('accepts the light body when the change is docs only', () => {
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: LIGHT, scope: 'docs' }), []);
  });

  each([['full'], [undefined]])('rejects the light body when the scope is %s', (scope) => {
    const problems = checkFormat({ title: TITLE, body: LIGHT, scope });
    assertProblems(problems, ['只用于只改文档的 PR']);
  });

  it('still accepts the full body on a docs-only change', () => {
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body(), scope: 'docs' }), []);
  });

  it('keeps the full rules for the full body', () => {
    const problems = checkFormat({ title: TITLE, body: body({ risks: '' }), scope: 'docs' });
    assert.ok(problems.some((problem) => problem.includes('风险与后续')));
  });

  it('requires the issue link, the change and both reports', () => {
    const light = LIGHT.replace('Closes #86', '#86').replace('交叉引用', '引用');
    assertProblems(checkFormat({ title: TITLE, body: light, scope: 'docs' }), [
      'Closes #编号',
      '交叉引用',
    ]);
    const empty = LIGHT.replace('把 #86 的决定写进 ADR 0013。', '无');
    assertProblems(checkFormat({ title: TITLE, body: empty, scope: 'docs' }), ['改动说明']);
  });

  it('still checks the title', () => {
    assertProblems(checkFormat({ title: 'docs: no summary', body: LIGHT, scope: 'docs' }), [
      '标题',
    ]);
  });

  it('reads the scope from PR_SCOPE on the command line', () => {
    assert.strictEqual(runCli('format', { title: TITLE, body: LIGHT, scope: 'docs' }).code, 0);
    assert.strictEqual(runCli('format', { title: TITLE, body: LIGHT }).code, 1);
  });
});

const SIMPLE = [
  '## 关联 Issue',
  'Closes #86',
  '## 改动说明',
  '调整状态页的颜色。',
  '',
  '验证级别：从简（只改样式）',
  `## ${SIMPLE_SECTION}`,
  'npm run verify:static 通过；测试：test_pages.py 12 个通过。',
].join('\n');

describe('verification levels (Issue #148, criterion 5)', () => {
  /** @param {string} name */
  const atLevel = (name) => body({ level: `验证级别：${name}` });

  each([
    ['docs', '只改文档（记录）'],
    ['docs', '标准（用户要求）'],
    ['light', '从简（只改样式）'],
    ['standard', '标准（读数）'],
    ['standard', '完整（改了守卫的条件）'],
    ['standard', '从简（用户决定：只改一行日志）'],
    ['full', '完整（按键）'],
  ])('scope %s accepts %s', (scope, level) => {
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: atLevel(level), scope }), []);
  });

  each([
    ['light', '只改文档（记录）', '低于最低级别“从简”'],
    ['standard', '从简（很简单）', '只有用户能降成“从简”'],
    ['standard', '只改文档（用户决定：赶时间）', '低于最低级别“标准”'],
    ['full', '标准（用户决定：赶时间）', '“完整”不能降低'],
    ['full', '从简（用户决定：赶时间）', '“完整”不能降低'],
    ['something else', '标准（用户决定）', '“完整”不能降低'],
  ])('scope %s rejects %s', (scope, level, fragment) => {
    const problems = checkFormat({ title: TITLE, body: atLevel(level), scope });
    assertProblems(problems, [fragment]);
  });

  each([[''], ['验证级别：标准'], ['验证级别：标准（ ）'], ['验证级别：随便（理由）']])(
    'requires a known level with a reason: %j',
    (level) => {
      const problems = checkFormat({ title: TITLE, body: body({ level }), scope: 'standard' });
      assertProblems(problems, ['要有单独一行“验证级别：标准（理由）”']);
    },
  );

  it('requires what CI cannot run to be reported', () => {
    const evidence = EVIDENCE.replace('真实画面测试：全部通过。E2E：不适用（没有界面）。', '');
    const full = checkFormat({ title: TITLE, body: body({ evidence }) });
    assertProblems(full, ['要写出真实画面测试', '要写出E2E']);
    const standard = body({ evidence, level: '验证级别：标准（读数）' });
    assertProblems(checkFormat({ title: TITLE, body: standard, scope: 'standard' }), [
      '要写出真实画面测试',
    ]);
  });

  it('accepts the short body for 从简, also when the owner lowered 标准', () => {
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: SIMPLE, scope: 'light' }), []);
    const lowered = SIMPLE.replace('只改样式', '用户决定：只改一行');
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: lowered, scope: 'standard' }), []);
  });

  it('rejects the short body at a higher level', () => {
    assertProblems(checkFormat({ title: TITLE, body: SIMPLE, scope: 'full' }), ['“完整”不能降低']);
    const standard = SIMPLE.replace('从简（只改样式）', '标准（读数）');
    assertProblems(checkFormat({ title: TITLE, body: standard, scope: 'standard' }), [
      '只用于“从简”级',
    ]);
  });

  it('requires the static checks and the tests in the short body', () => {
    const empty = SIMPLE.replace(/npm run verify:static.*/, '看过了。');
    assertProblems(checkFormat({ title: TITLE, body: empty, scope: 'light' }), [
      'verify:static',
      '测试',
    ]);
  });
});

describe('acceptance code blocks read only variables they set (Wakarito #126)', () => {
  /** @param {string[]} lines */
  const fenced = (lines) => ['  ```powershell', ...lines.map((l) => `  ${l}`), '  ```'].join('\n');

  it('accepts blocks that set every $env:AGL_* variable they read', () => {
    const acceptance = [
      '- [ ] 1. 启动（终端 A）：窗口出现',
      fenced([
        "$env:AGL_USER_DATA_DIR = Join-Path $env:TEMP 'agl-accept-12'",
        "$env:AGL_FAKE_MODEL = 'ok'",
        'Remove-Item Env:AGL_DEV_TOKEN -ErrorAction SilentlyContinue',
        'uv run python -m example',
        'Write-Host $env:AGL_USER_DATA_DIR',
      ]),
      '- [ ] 2. 操作（终端 B）：查看备份；正文里提到 `$env:AGL_FAKE_MODEL` 不算读取',
      fenced([
        "Get-ChildItem (Join-Path $env:TEMP 'agl-accept-12\\backups')",
        "$env:AGL_DEV_TOKEN = [Environment]::GetEnvironmentVariable('AGL_EVAL_TOKEN', 'User')",
      ]),
    ].join('\n');
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ acceptance }) }), []);
  });

  it('rejects a second-terminal block that reads a variable set in another step (Wakarito PR #125 item 10)', () => {
    const acceptance = [
      '- [ ] 1. 启动（终端 A）：窗口出现',
      fenced(["$env:AGL_USER_DATA_DIR = Join-Path $env:TEMP 'x'"]),
      '- [ ] 2. 操作（终端 B）：查看备份',
      fenced(["Get-ChildItem (Join-Path $env:AGL_USER_DATA_DIR 'backups')"]),
    ].join('\n');
    const problems = checkFormat({ title: TITLE, body: body({ acceptance }) });
    assert.strictEqual(problems.length, 1);
    assert.ok(problems[0].includes('第 2 项的代码块读取了 $env:AGL_USER_DATA_DIR'));
  });

  it('reports each unset variable once per block, braces and any letter case included', () => {
    const code = [
      'Remove-Item -Recurse ${env:AGL_USER_DATA_DIR}',
      'Write-Host $env:agl_user_data_dir $env:AGL_FAKE_MODEL',
      "if ($env:AGL_FAKE_MODEL -eq 'ok') {}",
    ];
    assertProblems(checkEnvReads(['- [ ] 3. 清理', fenced(code)].join('\n')), [
      '第 3 项的代码块读取了 $env:AGL_USER_DATA_DIR',
      '第 3 项的代码块读取了 $env:AGL_FAKE_MODEL',
    ]);
  });

  it('treats an assignment in any letter case as setting the variable', () => {
    const code = ["$env:agl_fake_model = 'ok'", 'Write-Host $env:AGL_FAKE_MODEL'];
    assert.deepStrictEqual(checkEnvReads(['- [ ] 1. 启动', fenced(code)].join('\n')), []);
  });

  it('rejects a read that comes before the assignment in the same block', () => {
    const code = ['Remove-Item -Recurse $env:AGL_USER_DATA_DIR', "$env:AGL_USER_DATA_DIR = 'x'"];
    assertProblems(checkEnvReads(['- [ ] 1. 清理', fenced(code)].join('\n')), [
      '第 1 项的代码块读取了 $env:AGL_USER_DATA_DIR',
    ]);
  });

  it('checks a last block whose closing fence is missing', () => {
    const acceptance = '- [ ] 1. 清理\n  ```powershell\n  Remove-Item $env:AGL_FAKE_MODEL';
    assert.strictEqual(checkEnvReads(acceptance).length, 1);
  });

  it('does not name the previous item for a block under an unnumbered box', () => {
    const acceptance = ['- [ ] 1. 准备', '- [ ] 启动', fenced(['Write-Host $env:AGL_FAKE_MODEL'])];
    assertProblems(checkEnvReads(acceptance.join('\n')), ['没有编号的复选框下的代码块']);
  });

  it('names a block that comes before the first box', () => {
    assertProblems(checkEnvReads(fenced(['Write-Host $env:AGL_FAKE_MODEL'])), [
      '复选框之前的代码块',
    ]);
  });

  it('holds for the acceptance example in the /pr skill', () => {
    const skill = readFileSync(new URL('../.claude/skills/pr/SKILL.md', import.meta.url), 'utf8');
    const example = /````markdown\r?\n([\s\S]*?)\r?\n\s*````/.exec(skill)?.[1];
    assert.ok(example.includes('（终端 B）'));
    const acceptance = (example ?? '').replace(/^ {3}/gm, '');
    assert.strictEqual(checkNumbering(acceptance), undefined);
    assert.deepStrictEqual(checkEnvReads(acceptance), []);
  });
});

describe('acceptance progress', () => {
  it('does not fail a PR whose acceptance boxes are not ticked yet (Wakarito ADR 0031)', () => {
    const acceptance = '- [ ] 1. 准备：运行\n- [ ] 2. 操作：按快捷键 → 预期：弹窗出现（标准 1）';
    assert.deepStrictEqual(checkFormat({ title: TITLE, body: body({ acceptance }) }), []);
  });
});

describe('escapeCommandData', () => {
  it('keeps a multi-line message on one line', () => {
    assert.strictEqual(escapeCommandData('a\r\nb\nc'), 'a%0D%0Ab%0Ac');
  });

  it('escapes % first, so text that looks like an escape stays literal', () => {
    assert.strictEqual(escapeCommandData('80% %0A'), '80%25 %250A');
  });
});

/**
 * Runs the script the way the PR workflow does: as its own Node process, with the PR text in
 * environment variables. `undefined` leaves a variable unset.
 * @param {string | undefined} mode
 * @param {{ title?: string, body?: string, scope?: string }} [pr]
 */
function runCli(mode, { title, body: prBody, scope } = {}) {
  /** @type {NodeJS.ProcessEnv} */
  const env = { ...process.env };
  delete env['PR_TITLE'];
  delete env['PR_BODY'];
  delete env['PR_SCOPE'];
  if (title !== undefined) env['PR_TITLE'] = title;
  if (prBody !== undefined) env['PR_BODY'] = prBody;
  if (scope !== undefined) env['PR_SCOPE'] = scope;
  const result = spawnSync(process.execPath, mode === undefined ? [SCRIPT] : [SCRIPT, mode], {
    env,
    encoding: 'utf8',
  });
  const lines = result.stdout.split(/\r?\n/).filter((line) => line !== '');
  return { code: result.status, lines, stderr: result.stderr };
}

describe('command line', () => {
  it('format: exits 0 with a success line for a well-formed PR', () => {
    const { code, lines } = runCli('format', { title: TITLE, body: body() });
    assert.strictEqual(code, 0);
    assert.deepStrictEqual(lines, ['PR 标题和正文格式正确']);
  });

  it('format: exits 1 and prints every problem as a one-line ::error:: annotation', () => {
    const { code, lines } = runCli('format', { title: 'fix: bad', body: '' });
    assert.strictEqual(code, 1);
    assert.ok(lines.length > 1);
    for (const line of lines) assert.match(line, /^::error::/);
  });

  it('format: treats missing environment variables as empty input instead of crashing', () => {
    const { code, lines } = runCli('format');
    assert.strictEqual(code, 1);
    assert.match(lines[0], /^::error::/);
  });

  it('format: rejects a title with half-width parentheses', () => {
    const { code, lines } = runCli('format', {
      title: 'chore(process): port workflow tooling (移植流程工具)',
      body: body(),
    });
    assert.strictEqual(code, 1);
    assert.strictEqual(lines.length, 1);
    assert.match(lines[0], /^::error::标题/);
  });

  it('format: escapes % first in quoted PR text, so text that looks like an escape stays literal', () => {
    const { code, lines } = runCli('format', {
      title: TITLE,
      body: body({ acceptance: '- [ ] 覆盖率达到 80% %0A' }),
    });
    assert.strictEqual(code, 1);
    assert.strictEqual(lines.length, 1);
    assert.match(lines[0], /^::error::/);
    assert.ok(lines[0].includes('实际是：覆盖率达到 80%25 %250A'));
  });

  it('accepts a body with Windows line endings (CRLF), as sent by the GitHub web editor', () => {
    const crlf = (/** @type {string} */ text) => text.replace(/\n/g, '\r\n');
    assert.strictEqual(runCli('format', { title: TITLE, body: crlf(body()) }).code, 0);

    const gap = runCli('format', {
      title: TITLE,
      body: crlf(body({ acceptance: '- [x] 1. a\n- [ ] 3. b' })),
    });
    assert.strictEqual(gap.code, 1);
    assert.strictEqual(gap.lines.length, 1);
    assert.ok(gap.lines[0].includes('实际是：3. b'));
  });

  // The acceptance mode went away with the 用户验收清单 check (Wakarito ADR 0031).
  each([['acceptance'], ['unknown'], [undefined]])('exits 2 with usage for mode %s', (mode) => {
    const { code, lines, stderr } = runCli(mode, { title: TITLE, body: body() });
    assert.strictEqual(code, 2);
    assert.deepStrictEqual(lines, []);
    assert.match(stderr, /^Usage: node scripts\/check-pr\.mjs format/);
  });
});
