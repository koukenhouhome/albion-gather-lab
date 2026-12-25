import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { after, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  LEVELS,
  RULES,
  changedFiles,
  classify,
  explain,
  isDocsPath,
  ruleOf,
  scopeOf,
} from './change-scope.mjs';

/**
 * At least one path per pattern of every rule, and what looks similar but is not covered by it.
 * @type {Record<string, string[]>}
 */
const PATHS = {
  full: [
    'packages/io/src/agl_io/input/controller.py',
    'packages/io/src/agl_io/capture/wgc.py',
    'packages/io/src/agl_io/_win32.py',
    'packages/io/src/agl_io/window.py',
    'packages/workbench/src/agl_workbench/hands.py',
    'packages/workbench/src/agl_workbench/agent_host.py',
    'packages/workbench/src/agl_workbench/agent_task.py',
    'packages/workbench/src/agl_workbench/clear_stop.py',
    'packages/workbench/src/agl_workbench/keys.py',
    'packages/workbench/src/agl_workbench/security.py',
    'packages/workbench/src/agl_workbench/reconcile.py',
    'packages/workbench/src/agl_workbench/evidence.py',
    'packages/workbench/src/agl_workbench/db/migrations/0001.sql',
    'scripts/workspace.mjs',
    'scripts/claude-hooks.mjs',
    'scripts/git-hooks.mjs',
    'scripts/change-scope.mjs',
    'scripts/check-pr.mjs',
    '.githooks/pre-push',
    '.claude/settings.json',
    '.github/workflows/ci.yml',
  ],
  standard: [
    'packages/io/src/agl_io/testing.py',
    'packages/agent/src/agl_agent/state/tree.py',
    'packages/workbench/src/agl_workbench/web.py',
    'packages/new/src/x.py',
    'scripts/repo-status.mjs',
    'scripts/README.md',
    '.claude/skills/play/SKILL.md',
    '.claude/skills/start/SKILL.md',
    '.claude/skills/pr/SKILL.md',
    '.claude/skills/done/SKILL.md',
    '.github/dependabot.yml',
    'assets/manifest.toml',
    'packages/io/README.md',
    'package.json',
    'pyproject.toml',
    'uv.lock',
    'mydocs/x.md',
    'some-new-directory/file.txt',
  ],
  light: [
    'packages/io/tests/test_window.py',
    'tests/test_asset_manifest.py',
    'conftest.py',
    'scripts/change-scope.test.mjs',
    'packages/workbench/src/agl_workbench/templates/live.html',
    'packages/workbench/src/agl_workbench/static/workbench.css',
    'docs/models/tin_ore_v2.md',
    'docs/diagram.png',
    'docs/README.md.bak',
    'CLAUDE.md',
    'AGENTS.md',
    'assets/README.md',
    '.github/ISSUE_TEMPLATE/3-task.yml',
    '.github/pull_request_template.md',
    '.claude/skills/next/SKILL.md',
    '.claude/skills/issue/SKILL.md',
  ],
  docs: ['docs/WORKFLOW.md', 'docs/game/README.md', 'docs/trials/a/b.md', 'README.md'],
};

describe('rules (Issue #148, criterion 1)', () => {
  for (const [level, paths] of Object.entries(PATHS)) {
    for (const path of paths) {
      it(`${path} is ${level}`, () => {
        assert.equal(ruleOf(path).level, level);
        assert.equal(isDocsPath(path), level === 'docs');
      });
    }
  }

  it('covers every pattern of every rule above', () => {
    const paths = Object.values(PATHS).flat();
    for (const rule of RULES) {
      for (const pattern of rule.patterns) {
        assert.ok(
          paths.some((path) => pattern.test(path) && ruleOf(path) === rule),
          `no example for ${pattern}`,
        );
      }
    }
  });
});

describe('scopeOf', () => {
  it('takes the highest level of a mixed change, whatever the order', () => {
    const one = Object.fromEntries(LEVELS.map((level) => [level, PATHS[level][0]]));
    assert.equal(scopeOf([one.docs]), 'docs');
    assert.equal(scopeOf([one.docs, one.light]), 'light');
    assert.equal(scopeOf([one.light, one.standard, one.docs]), 'standard');
    assert.equal(scopeOf([one.docs, one.full, one.standard, one.light]), 'full');
  });

  it('no changes take the highest level', () => {
    assert.equal(scopeOf([]), 'full');
    assert.equal(scopeOf(['', '  ']), 'full');
  });

  it('ignores blank lines from git output', () => {
    assert.equal(scopeOf(['docs/WORKFLOW.md', '']), 'docs');
  });
});

describe('explain', () => {
  it('names the files and the rule that decided', () => {
    const text = explain(classify(['docs/WORKFLOW.md', 'scripts/workspace.mjs']));
    assert.match(text, /最低级别：完整（full）/);
    assert.match(text, /决定级别 → 完整：会删除或拦截东西的脚本.*\n {2}scripts\/workspace\.mjs/);
    assert.match(text, /\n只改文档：文档\n {2}docs\/WORKFLOW\.md/);
  });

  it('counts the files of a long list instead of printing them all', () => {
    const files = Array.from({ length: 12 }, (_, index) => `docs/${index}.md`);
    assert.match(explain(classify(files)), /另外 2 个/);
  });
});

describe('changedFiles', () => {
  const repo = mkdtempSync(join(tmpdir(), 'agl-scope-'));
  after(() => rmSync(repo, { recursive: true, force: true }));
  const git = (/** @type {string[]} */ ...args) => {
    const identity = ['-c', 'user.name=t', '-c', 'user.email=t@example.invalid'];
    const result = spawnSync('git', [...identity, ...args], { cwd: repo, encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr);
  };

  it('keeps a non-ASCII name readable, so its rule still applies', () => {
    const path = 'packages/io/src/agl_io/input/按键.py';
    git('init', '--quiet');
    git('commit', '--quiet', '--allow-empty', '-m', 'base');
    mkdirSync(dirname(join(repo, path)), { recursive: true });
    writeFileSync(join(repo, path), '');
    git('add', '-A');
    git('commit', '--quiet', '-m', 'change');
    const files = changedFiles('HEAD~1', 'HEAD', repo);
    assert.deepEqual(files, [path]);
    assert.equal(scopeOf(files), 'full');
  });
});

describe('command line', () => {
  const script = fileURLToPath(new URL('./change-scope.mjs', import.meta.url));

  it('prints only the level on standard output, the reasons on standard error', () => {
    const result = spawnSync(process.execPath, [script, 'HEAD', 'HEAD'], { encoding: 'utf8' });
    assert.equal(result.status, 0);
    assert.equal(result.stdout, 'full\n');
    assert.match(result.stderr, /没有改动的文件/);
  });

  it('fails with no level when git does', () => {
    const result = spawnSync(process.execPath, [script, 'no-such-ref'], { encoding: 'utf8' });
    assert.equal(result.status, 2);
    assert.equal(result.stdout, '');
  });
});
