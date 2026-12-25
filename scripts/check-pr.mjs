// @ts-check
// Checks a pull request's title and body against .github/pull_request_template.md.
//
//   node scripts/check-pr.mjs format   title + required sections and subsections + acceptance box
//                                      numbering + acceptance code blocks that read a
//                                      $env:AGL_* variable they do not set
//
// PR_SCOPE is the lowest verification level of the changed files (Issue #148); CI sets it from
// scripts/change-scope.mjs. The body names its level in 改动说明, “验证级别：标准（理由）”, and may
// not name a lower one, except that the owner may lower 标准 to 从简 (“用户决定” in the reason).
// Two shorter bodies replace 验证与证据, 用户验收 and 风险与后续 with one section:
//   - docs only (Issue #95): “## 验证（轻量通道）” with the verify:docs result and the
//     cross-reference check; it is its own level, so it needs no level line;
//   - 从简: “## 验证（从简）” with the static checks and the tests that were run.
//
// Whether the acceptance boxes are ticked is not checked: acceptance is the owner's own step, and
// GitHub's PR list already shows the task progress (Wakarito ADR 0031, adopted by ADR 0003).
//
// The title, body and scope come from the PR_TITLE, PR_BODY and PR_SCOPE environment variables. The workflow
// passes them through `env:` rather than inline `${{ }}` expressions, so PR text can never be
// executed as shell code (script injection).
import { pathToFileURL } from 'node:url';
import { LEVELS, LEVEL_NAMES } from './change-scope.mjs';

/** @typedef {import('./change-scope.mjs').Level} Level */

export const TITLE_PATTERN =
  /^(feat|fix|docs|refactor|test|chore|build|ci|perf|revert)(\([a-z0-9-]+\))?!?: [^\s（].*（.+）$/;

export const SECTIONS = {
  issue: '关联 Issue',
  change: '改动说明',
  evidence: '验证与证据',
  acceptance: '用户验收',
  risks: '风险与后续',
};

/**
 * The `###` subsections each `##` section must contain (Wakarito ADR 0032, adopted by ADR 0003). Every one needs content or
 * “无（原因）”, so a missing comparison or an unverified case cannot be left out silently.
 * @type {Record<string, string[]>}
 */
export const SUBSECTIONS = {
  [SECTIONS.evidence]: ['自动检查', 'AI 审查', '前后对比', '验收标准对照'],
  [SECTIONS.risks]: ['未验证', '决定记录', '后续'],
};

/** The one section that replaces 验证与证据, 用户验收 and 风险与后续 when only documents change. */
export const LIGHT_SECTION = '验证（轻量通道）';
/** What that section must report (Issue #95, 做法 4). */
const LIGHT_MENTIONS = ['verify:docs', '交叉引用'];
/** The same for the level 从简 (Issue #148). */
export const SIMPLE_SECTION = '验证（从简）';
const SIMPLE_MENTIONS = ['verify:static', '测试'];
/**
 * What 自动检查 must report at a level, if only to say why it does not apply: CI skips these.
 * @type {Partial<Record<Level, string[]>>}
 */
const EVIDENCE_MENTIONS = { standard: ['真实画面测试'], full: ['真实画面测试', 'E2E'] };
const LEVEL_LINE = new RegExp(
  `^验证级别：[ \\t]*(${Object.values(LEVEL_NAMES).join('|')})[ \\t]*[（(](.*\\S.*)[）)]`,
  'm',
);
/** The words in the reason that say the owner lowered the level. */
const OWNER_DECIDED = '用户决定';

const REQUIRED = [SECTIONS.issue, SECTIONS.change, SECTIONS.evidence];
const OPTIONAL = [SECTIONS.acceptance, SECTIONS.risks];
const CLOSING_KEYWORD = /\b(close[sd]?|fix(e[sd])?|resolve[sd]?) #\d+\b/i;
// A number after `Closes #80` that has no keyword of its own, such as `Closes #80, #79`: GitHub
// closes only the first (#115). A blank or plain new line ends the list, so a line that only
// mentions another issue is fine.
const BARE_AFTER_CLOSING =
  /\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?) #\d+(?:[ \t]*[（(][^（）()\n]*[）)])?(?:(?:\s*(?:[,，、;；/&+]|and\b|以及|和|与|及))+\s*|[ \t]+)#(\d+)/i;
const NONE_WITH_REASON = /^无[（(].+[）)]/;
const BOX = /^\s*[-*] \[( |x|X)\] (.*)$/gm;
const NUMBER = /^(\d+)\. /;

/**
 * Splits a markdown body into `## heading` sections, ignoring HTML comments.
 * @param {string} body
 * @returns {Map<string, string>}
 */
export function parseSections(body) {
  return splitByHeading(
    body.replace(/<!--[\s\S]*?-->/g, '').replace(/\r\n/g, '\n'),
    /^## (.+?)\s*$/,
  );
}

/**
 * Splits the content of one `##` section into its `###` subsections. Text before the first `###`
 * heading is not part of any subsection; deeper headings such as `#### 对比 1` stay inside theirs.
 * @param {string} content a section as returned by parseSections (comments already removed)
 * @returns {Map<string, string>}
 */
export function parseSubsections(content) {
  return splitByHeading(content, /^### (.+?)\s*$/);
}

/**
 * @param {string} text
 * @param {RegExp} pattern matches a heading line and captures its title
 * @returns {Map<string, string>}
 */
function splitByHeading(text, pattern) {
  const sections = new Map();
  let current = null;
  let lines = [];
  let inFence = false;
  for (const line of text.split('\n')) {
    // A heading quoted inside a fenced code block is text, not a heading.
    if (/^\s*(```|~~~)/.test(line)) inFence = !inFence;
    const heading = inFence ? null : pattern.exec(line);
    if (heading?.[1]) {
      if (current !== null) sections.set(current, lines.join('\n').trim());
      current = heading[1];
      lines = [];
    } else if (current !== null) {
      lines.push(line);
    }
  }
  if (current !== null) sections.set(current, lines.join('\n').trim());
  return sections;
}

/**
 * @param {{ title: string, body: string, scope?: string }} pr scope is change-scope.mjs's verdict;
 *   anything that is not one of its levels (including none) means `full`
 * @returns {string[]} problems; empty when the PR is well-formed
 */
export function checkFormat({ title, body, scope = 'full' }) {
  const problems = [];
  if (!TITLE_PATTERN.test(title.trim())) {
    problems.push(
      '标题需要是“英文约定式提交 + 全角括号中文说明”，例如：chore(process): port workflow tooling（移植流程工具）',
    );
  }
  const sections = parseSections(body);
  const minimum = LEVELS.find((level) => level === scope) ?? 'full';
  if (sections.has(LIGHT_SECTION)) {
    if (minimum !== 'docs') {
      problems.push(
        `“## ${LIGHT_SECTION}”只用于只改文档的 PR；scripts/change-scope.mjs 判定这个 PR 的最低级别是“${LEVEL_NAMES[minimum]}”，请按这个级别写正文`,
      );
      return problems;
    }
    return [...problems, ...checkShort(sections, LIGHT_SECTION, LIGHT_MENTIONS)];
  }
  const { declared, problem: levelProblem } = checkLevel(sections.get(SECTIONS.change), minimum);
  if (levelProblem) problems.push(levelProblem);
  if (sections.has(SIMPLE_SECTION)) {
    if (declared && declared !== 'light') {
      problems.push(
        `“## ${SIMPLE_SECTION}”只用于“从简”级；这个 PR 写的是“${LEVEL_NAMES[declared]}”，请按完整模板写`,
      );
      return problems;
    }
    return [...problems, ...checkShort(sections, SIMPLE_SECTION, SIMPLE_MENTIONS)];
  }
  for (const name of [...REQUIRED, ...OPTIONAL]) {
    if (!sections.has(name)) problems.push(`缺少小节“## ${name}”`);
  }
  for (const name of REQUIRED) {
    const content = sections.get(name);
    if (content === undefined) continue;
    if (!content || content.startsWith('无')) problems.push(`必填小节“${name}”不能为空或写“无”`);
  }
  problems.push(...checkClosing(sections.get(SECTIONS.issue)));
  for (const name of OPTIONAL) {
    const content = sections.get(name);
    if (content === undefined) continue;
    const problem = fillProblem(name, content);
    if (problem) problems.push(problem);
  }
  for (const [parent, names] of Object.entries(SUBSECTIONS)) {
    const content = sections.get(parent);
    if (content === undefined) continue;
    const subsections = parseSubsections(content);
    for (const name of names) {
      const sub = subsections.get(name);
      if (sub === undefined) problems.push(`“## ${parent}”下缺少小节“### ${name}”`);
      else {
        const problem = fillProblem(name, sub);
        if (problem) problems.push(problem);
      }
    }
  }
  const automatic = parseSubsections(sections.get(SECTIONS.evidence) ?? '').get('自动检查');
  for (const mention of (declared && automatic && EVIDENCE_MENTIONS[declared]) || []) {
    if (!automatic?.includes(mention)) {
      problems.push(
        `“${LEVEL_NAMES[/** @type {Level} */ (declared)]}”级的“自动检查”要写出${mention}的结果，不适用时写原因（docs/WORKFLOW.md 第 2 节“验证分级”）`,
      );
    }
  }
  const acceptance = sections.get(SECTIONS.acceptance) ?? '';
  const numbering = checkNumbering(acceptance);
  if (numbering) problems.push(numbering);
  problems.push(...checkEnvReads(acceptance));
  return problems;
}

/**
 * @param {string | undefined} content the 关联 Issue section
 * @returns {string[]}
 */
function checkClosing(content) {
  if (!content) return [];
  if (!CLOSING_KEYWORD.test(content)) return [`“${SECTIONS.issue}”需要写成 Closes #编号`];
  const bare = BARE_AFTER_CLOSING.exec(content);
  if (!bare) return [];
  return [
    `“${SECTIONS.issue}”里的 #${bare[1]} 前面没有关键字，GitHub 不会关闭它；每个 Issue 单独写一行 Closes #编号，只是提到的 Issue 另起一行`,
  ];
}

/**
 * Finds the level the PR names and compares it with the lowest one its files allow.
 * @param {string | undefined} content the 改动说明 section; a missing one is reported elsewhere
 * @param {Level} minimum
 * @returns {{ declared?: Level, problem?: string }}
 */
function checkLevel(content, minimum) {
  if (!content) return {};
  const line = LEVEL_LINE.exec(content);
  const declared = LEVELS.find((level) => LEVEL_NAMES[level] === line?.[1]);
  if (!line || !declared) {
    return {
      problem: `“${SECTIONS.change}”里要有单独一行“验证级别：${LEVEL_NAMES[minimum]}（理由）”；最低级别由 scripts/change-scope.mjs 按文件判定`,
    };
  }
  if (LEVELS.indexOf(declared) >= LEVELS.indexOf(minimum)) return { declared };
  if (minimum === 'standard' && declared === 'light') {
    if (line[2]?.includes(OWNER_DECIDED)) return { declared };
    return {
      declared,
      problem: `最低级别是“标准”；只有用户能降成“从简”，这时写成“验证级别：从简（${OWNER_DECIDED}：……）”`,
    };
  }
  return {
    declared,
    problem: `验证级别“${LEVEL_NAMES[declared]}”低于最低级别“${LEVEL_NAMES[minimum]}”${minimum === 'full' ? '，“完整”不能降低，要例外就改 scripts/change-scope.mjs 的规则' : ''}`,
  };
}

/**
 * A short body: 关联 Issue, 改动说明 and its one verification section are required; the full
 * template's other sections are not.
 * @param {Map<string, string>} sections
 * @param {string} section the verification section
 * @param {string[]} mentions what it must report
 * @returns {string[]}
 */
function checkShort(sections, section, mentions) {
  const problems = [];
  for (const name of [SECTIONS.issue, SECTIONS.change, section]) {
    const content = sections.get(name);
    if (content === undefined) problems.push(`缺少小节“## ${name}”`);
    else if (!content || content.startsWith('无')) {
      problems.push(`必填小节“${name}”不能为空或写“无”`);
    }
  }
  problems.push(...checkClosing(sections.get(SECTIONS.issue)));
  const report = sections.get(section);
  if (report) {
    for (const mention of mentions) {
      if (!report.includes(mention)) {
        problems.push(`“${section}”要写出 ${mention} 的结果（docs/WORKFLOW.md 第 3 节）`);
      }
    }
  }
  return problems;
}

/**
 * A section that may say 无 must have content, and 无 must come with a reason.
 * @param {string} name
 * @param {string} content
 * @returns {string | undefined}
 */
function fillProblem(name, content) {
  if (!content) return `小节“${name}”为空；没有内容时写“无（原因）”`;
  if (content.startsWith('无') && !NONE_WITH_REASON.test(content)) {
    return `小节“${name}”写“无”时要附原因，例如：无（纯文档改动）`;
  }
  return undefined;
}

/**
 * Checks that the acceptance boxes are numbered 1, 2, 3, … in their text, so a comment such as
 * “第 5 项失败” always points at the same item. The number is written as text after the box
 * rather than as an ordered list, because GitHub renumbers ordered lists by itself.
 * @param {string} content the body of the acceptance section
 * @returns {string | undefined} the first problem, if any
 */
export function checkNumbering(content) {
  const items = [...content.matchAll(BOX)].map((box) => box[2]?.trim() ?? '');
  for (const [index, item] of items.entries()) {
    const expected = String(index + 1);
    if (NUMBER.exec(item)?.[1] === expected) continue;
    const shown = item.length > 40 ? `${item.slice(0, 40)}…` : item;
    return `“${SECTIONS.acceptance}”的复选框要从 1 开始连续编号，写成“- [ ] 1. 准备：……”；第 ${expected} 个复选框应以“${expected}. ”开头，实际是：${shown}`;
  }
  return undefined;
}

const FENCE = /^\s*(```|~~~)/;
const BOX_LINE = /^\s*[-*] \[[ xX]\] (.*)$/;
// `$env:AGL_X` or `${env:AGL_X}`; `Remove-Item Env:AGL_X` and
// `[Environment]::GetEnvironmentVariable(...)` are not reads of the terminal's own variables.
const ENV_REF = /\$\{?env:(AGL_\w+)\}?/gi;
const ENV_ASSIGN = /\$\{?env:(AGL_\w+)\}?\s*=(?!=)/gi;

/**
 * Checks that every code block in the acceptance section that reads a `$env:AGL_*` variable
 * also sets it in the same block (Wakarito #126). The owner copies one block at a time, often into a second
 * terminal that never saw the variables an earlier step set, so a block that relies on them fails
 * there (Wakarito PR #125, items 7 and 10). Variable names are compared case-insensitively, as PowerShell
 * does on Windows.
 * @param {string} content the body of the acceptance section
 * @returns {string[]} one problem per block and variable
 */
export function checkEnvReads(content) {
  /** @type {string[]} */
  const problems = [];
  /** @type {string | null} null before the first box, '' under a box without a number */
  let item = null;
  /** @type {string[] | null} */
  let block = null;
  /** @param {string[]} lines */
  const check = (lines) => {
    const where = item === null ? '复选框之前' : item ? `第 ${item} 项` : '没有编号的复选框下';
    for (const name of unsetReads(lines.join('\n'))) {
      problems.push(
        `“${SECTIONS.acceptance}”${where}的代码块读取了 $env:${name}，却没有在同一块里先设置；每个代码块要能在写明的终端里单独运行：直接写出路径（例如 Join-Path $env:TEMP '…'），或在这一块里先重新设置它`,
      );
    }
  };
  for (const line of content.split('\n')) {
    if (block === null) {
      if (FENCE.test(line)) block = [];
      const box = BOX_LINE.exec(line);
      // A box without a number names no item; the numbering check reports it separately.
      if (box) item = NUMBER.exec(box[1] ?? '')?.[1] ?? '';
      continue;
    }
    if (!FENCE.test(line)) {
      block.push(line);
      continue;
    }
    check(block);
    block = null;
  }
  // A block whose closing fence is missing still reaches the owner as code.
  if (block !== null) check(block);
  return problems;
}

/**
 * @param {string} code one code block
 * @returns {Set<string>} upper-cased names read before any assignment in the block
 */
function unsetReads(code) {
  /** @type {Map<string, number>} name → offset of its first assignment */
  const firstAssign = new Map();
  for (const m of code.matchAll(ENV_ASSIGN)) {
    const name = m[1]?.toUpperCase() ?? '';
    if (!firstAssign.has(name)) firstAssign.set(name, m.index);
  }
  const unset = new Set();
  for (const m of code.matchAll(ENV_REF)) {
    const name = m[1]?.toUpperCase() ?? '';
    const assignedAt = firstAssign.get(name);
    if (assignedAt === undefined || m.index < assignedAt) unset.add(name);
  }
  return unset;
}

/**
 * Escapes text for a GitHub Actions workflow command such as `::error::`, which must stay on one
 * line. `%` goes first; otherwise the `%0A` produced for newlines would be escaped again.
 * @param {string} text
 */
export function escapeCommandData(text) {
  return text.replace(/%/g, '%25').replace(/\r/g, '%0D').replace(/\n/g, '%0A');
}

function main() {
  const mode = process.argv[2];
  const title = process.env['PR_TITLE'] ?? '';
  const body = process.env['PR_BODY'] ?? '';
  const scope = process.env['PR_SCOPE'] ?? 'full';
  if (mode === 'format') {
    const problems = checkFormat({ title, body, scope });
    for (const problem of problems) console.log(`::error::${escapeCommandData(problem)}`);
    if (problems.length === 0) console.log('PR 标题和正文格式正确');
    process.exitCode = problems.length === 0 ? 0 : 1;
  } else {
    console.error('Usage: node scripts/check-pr.mjs format');
    process.exitCode = 2;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
