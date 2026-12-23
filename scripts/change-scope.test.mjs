import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { isDocsPath, scopeOf } from './change-scope.mjs';

describe('scopeOf (Issue #95, criterion 2)', () => {
  it('docs only', () => {
    assert.equal(scopeOf(['docs/WORKFLOW.md', 'docs/adr/0013-x.md', 'README.md']), 'docs');
  });

  it('docs and code', () => {
    assert.equal(scopeOf(['docs/WORKFLOW.md', 'packages/io/src/agl_io/input.py']), 'full');
  });

  it('code only', () => {
    assert.equal(scopeOf(['scripts/check-pr.mjs', 'package.json']), 'full');
  });

  it('no changes take the full track', () => {
    assert.equal(scopeOf([]), 'full');
    assert.equal(scopeOf(['', '  ']), 'full');
  });

  it('ignores blank lines from git output', () => {
    assert.equal(scopeOf(['docs/WORKFLOW.md', '']), 'docs');
  });
});

describe('isDocsPath', () => {
  for (const path of [
    'docs/WORKFLOW.md',
    'docs/game/README.md',
    'docs/trials/a/b.md',
    'README.md',
  ]) {
    it(`${path} is documentation`, () => assert.equal(isDocsPath(path), true));
  }
  for (const path of [
    'CLAUDE.md',
    'AGENTS.md',
    '.claude/skills/pr/SKILL.md',
    '.github/pull_request_template.md',
    'docs/models/tin_ore_v2.md',
    'assets/README.md',
    'packages/io/README.md',
    'docs/diagram.png',
    'docs/README.md.bak',
    'scripts/README.md',
    'mydocs/x.md',
  ]) {
    it(`${path} is not documentation`, () => assert.equal(isDocsPath(path), false));
  }
});
