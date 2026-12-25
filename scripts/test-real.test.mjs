import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, describe, it } from 'node:test';
import { definedGroups, lastLine, missingData, pool, realTestFiles } from './test-real.mjs';

const dir = mkdtempSync(join(tmpdir(), 'agl-test-real-'));
after(() => rmSync(dir, { recursive: true, force: true }));

describe('realTestFiles (Issue #148, criterion 6)', () => {
  it('finds the files by name, in every package and in tests/', () => {
    for (const path of [
      'packages/b/tests/test_new_real.py',
      'packages/a/tests/deep/test_x_real.py',
      'packages/a/tests/test_x.py',
      'packages/a/src/not_a_test_real.py',
      'tests/test_y_real.py',
    ]) {
      mkdirSync(join(dir, path, '..'), { recursive: true });
      writeFileSync(join(dir, path), '');
    }
    assert.deepEqual(realTestFiles(dir), [
      'packages/a/tests/deep/test_x_real.py',
      'packages/b/tests/test_new_real.py',
      'tests/test_y_real.py',
    ]);
  });
});

describe('definedGroups', () => {
  const toml = (/** @type {string} */ groups) =>
    `[project]\nocr = 1\n[dependency-groups]\ndev = ["ruff"]\n${groups}\n[tool.uv]\nocr = 2\n`;

  it('uses only the groups that exist', () => {
    assert.deepEqual(definedGroups(toml('detect = ["torch"]')), ['detect']);
    assert.deepEqual(definedGroups(toml('detect = []\nocr = []')), ['detect', 'ocr']);
    assert.deepEqual(definedGroups(toml('# detect = []')), []);
    assert.deepEqual(definedGroups('[project]\n'), []);
  });

  it('reads Windows line endings and a table at the end of the file', () => {
    const text = '[dependency-groups]\r\ndetect = []\r\nocr = []\r\n';
    assert.deepEqual(definedGroups(text), ['detect', 'ocr']);
  });
});

describe('missingData', () => {
  it('says what is missing', () => {
    assert.match(missingData(undefined) ?? '', /没有设置环境变量 AGL_DATA_ROOT/);
    assert.match(missingData('') ?? '', /没有设置环境变量 AGL_DATA_ROOT/);
    assert.match(missingData(join(dir, 'gone')) ?? '', /不存在：.*gone/);
    assert.equal(missingData(dir), undefined);
  });
});

describe('pool', () => {
  it('keeps the order and never runs more than the limit', async () => {
    let running = 0;
    let most = 0;
    const results = await pool([30, 5, 20, 1, 10], 2, async (ms) => {
      running += 1;
      most = Math.max(most, running);
      await new Promise((resolve) => setTimeout(resolve, ms));
      running -= 1;
      return ms * 2;
    });
    assert.deepEqual(results, [60, 10, 40, 2, 20]);
    assert.equal(most, 2);
  });
});

describe('lastLine', () => {
  it('is the summary pytest ends with', () => {
    assert.equal(lastLine('x\n===== 9 passed in 1.20s =====\r\n\n'), '9 passed in 1.20s');
    assert.equal(lastLine(''), '（没有输出）');
  });
});
