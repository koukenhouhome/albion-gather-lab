// @ts-check
// Decides how much verification a branch needs before its pull request (Issue #148; the docs-only
// track is Issue #95). docs/WORKFLOW.md, section 2, says what each level has to do.
//
//   node scripts/change-scope.mjs [base] [head]
//
// Prints one word on standard output, `docs`, `light`, `standard` or `full`, and on standard error
// which rule put which files there. base defaults to origin/main and head to HEAD; the changed
// files are those of `git diff --name-only base...head` (since the merge base, as a PR shows them).
// `/pr` runs it locally; CI runs it to skip the Python job for `docs` and to tell
// `check-pr.mjs format` the lowest level the PR body may declare. Both use these rules.
//
// The result is a minimum: a path cannot show that an ordinary file now changes a guard, so Claude
// raises the level when a change is riskier than its path. The highest level among the files wins,
// and a file no rule knows is `standard`, so a new directory is never waved through.
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

/** @typedef {'docs' | 'light' | 'standard' | 'full'} Level */
/** @typedef {{ level: Level, why: string, patterns: RegExp[] }} Rule */

/**
 * Lowest first.
 * @type {Level[]}
 */
export const LEVELS = ['docs', 'light', 'standard', 'full'];

/** @type {Record<Level, string>} the names the workflow, the skills and the PR body use */
export const LEVEL_NAMES = { docs: '只改文档', light: '从简', standard: '标准', full: '完整' };

/**
 * The first matching rule decides, so the riskiest come first.
 * @type {Rule[]}
 */
export const RULES = [
  {
    level: 'full',
    why: '按键、窗口和截屏后端',
    patterns: [
      /^packages\/io\/src\/agl_io\/(?:input|capture)\//,
      /^packages\/io\/src\/agl_io\/(?:_win32|window)\.py$/,
    ],
  },
  {
    level: 'full',
    why: '工作台的租约、守卫、急停和鉴权',
    patterns: [
      /^packages\/workbench\/src\/agl_workbench\/(?:hands|agent_host|agent_task|clear_stop|keys|security|reconcile)\.py$/,
    ],
  },
  {
    level: 'full',
    why: '数据库，或会删除运行数据的代码',
    patterns: [
      /^packages\/workbench\/src\/agl_workbench\/db\//,
      // Rolls old runs off the disk (shutil.rmtree).
      /^packages\/workbench\/src\/agl_workbench\/evidence\.py$/,
    ],
  },
  {
    level: 'full',
    why: '会删除或拦截东西的脚本、钩子和 CI 配置',
    patterns: [
      /^scripts\/(?:workspace|claude-hooks|git-hooks|change-scope|check-pr)\.mjs$/,
      /^\.githooks\//,
      /^\.claude\/settings\.json$/,
      /^\.github\/workflows\//,
    ],
  },
  {
    // Markdown outside this rule is not documentation: CLAUDE.md, AGENTS.md and .claude/ change how
    // Claude works, and docs/models/ holds the model cards that tests/test_asset_manifest.py checks.
    level: 'docs',
    why: '文档',
    patterns: [/^docs\/(?!models\/)(?:[^/]+\/)*[^/]+\.md$/, /^README\.md$/],
  },
  {
    level: 'light',
    why: '测试',
    patterns: [
      /^packages\/[^/]+\/tests\//,
      /^tests\//,
      /^conftest\.py$/,
      /^scripts\/[^/]+\.test\.mjs$/,
    ],
  },
  {
    level: 'light',
    why: '页面文字和样式',
    patterns: [/^packages\/workbench\/src\/agl_workbench\/(?:templates|static)\//],
  },
  {
    level: 'light',
    why: '说明性文件、模型卡、Issue 和 PR 模板',
    patterns: [
      /^docs\//,
      /^(?:CLAUDE|AGENTS)\.md$/,
      /^assets\/README\.md$/,
      /^\.github\/ISSUE_TEMPLATE\//,
      /^\.github\/pull_request_template\.md$/,
    ],
  },
  {
    // Not /play: it clears the emergency stop and operates the game. Not /start, /pr and /done:
    // they create and delete worktrees, push and archive sessions.
    level: 'light',
    why: '只读或只写 Issue 的技能',
    patterns: [/^\.claude\/skills\/(?:next|issue)\//],
  },
];

/** @type {Rule} */
const DEFAULT_RULE = { level: 'standard', why: '其他文件（没有专门的规则）', patterns: [] };

/**
 * @param {string} path a repository-relative path with forward slashes, as git prints it
 * @returns {Rule}
 */
export function ruleOf(path) {
  return RULES.find((rule) => rule.patterns.some((pattern) => pattern.test(path))) ?? DEFAULT_RULE;
}

/**
 * @param {string} path
 * @returns {boolean}
 */
export function isDocsPath(path) {
  return ruleOf(path).level === 'docs';
}

/**
 * An empty change list is `full`: with nothing to go on, the full checks are the safe choice.
 * @param {string[]} paths changed files
 * @returns {{ level: Level, groups: { rule: Rule, files: string[] }[] }} the groups, highest first
 */
export function classify(paths) {
  /** @type {Map<Rule, string[]>} */
  const byRule = new Map();
  for (const path of paths.map((line) => line.trim()).filter(Boolean)) {
    const rule = ruleOf(path);
    byRule.set(rule, [...(byRule.get(rule) ?? []), path]);
  }
  const groups = [...byRule]
    .map(([rule, files]) => ({ rule, files }))
    .sort((a, b) => LEVELS.indexOf(b.rule.level) - LEVELS.indexOf(a.rule.level));
  return { level: groups[0]?.rule.level ?? 'full', groups };
}

/**
 * @param {string[]} paths changed files
 * @returns {Level}
 */
export function scopeOf(paths) {
  return classify(paths).level;
}

/** Files listed per rule before the rest are only counted. */
const SHOWN = 10;

/**
 * @param {ReturnType<typeof classify>} result
 * @returns {string}
 */
export function explain({ level, groups }) {
  const lines = [`最低级别：${LEVEL_NAMES[level]}（${level}）`];
  if (groups.length === 0) lines.push('没有改动的文件，按最高级别处理');
  for (const { rule, files } of groups) {
    const mark = rule.level === level ? '决定级别 → ' : '';
    lines.push(`${mark}${LEVEL_NAMES[rule.level]}：${rule.why}`);
    lines.push(...files.slice(0, SHOWN).map((file) => `  ${file}`));
    if (files.length > SHOWN) lines.push(`  ……另外 ${files.length - SHOWN} 个`);
  }
  return lines.join('\n');
}

/**
 * @param {string} base
 * @param {string} head
 * @param {string} [cwd]
 * @returns {string[]}
 */
export function changedFiles(base, head, cwd) {
  // -z: without it git quotes and escapes a name with non-ASCII characters, and no rule matches it.
  const result = spawnSync(
    'git',
    ['diff', '--name-only', '--no-renames', '-z', `${base}...${head}`],
    { cwd, encoding: 'utf8' },
  );
  if (result.status !== 0) {
    throw new Error(`git diff ${base}...${head} failed: ${result.stderr.trim()}`);
  }
  return result.stdout.split('\0').filter(Boolean);
}

function main() {
  const [base = 'origin/main', head = 'HEAD'] = process.argv.slice(2);
  try {
    const result = classify(changedFiles(base, head));
    console.error(explain(result));
    console.log(result.level);
  } catch (error) {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 2;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
