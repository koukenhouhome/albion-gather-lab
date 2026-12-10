import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { compareMarkdown, linkImages, parseCompareArgs } from './evidence-md.mjs';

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

const SCRIPT = fileURLToPath(new URL('./evidence-md.mjs', import.meta.url));
const URL_A = 'https://github.com/user-attachments/assets/63ee6ad1-8e54-4a4c-87b4-e0dc9a851a1c';
const URL_B = 'https://github.com/user-attachments/assets/a6f8e799-883d-4a4c-9a3c-a74b8bff0ea5';

describe('compareMarkdown', () => {
  const evidenceDir = resolve('/w/.work/evidence');
  const bodyDir = resolve('/w/.work/drafts');

  it('puts before above after, with paths relative to the body directory', () => {
    const { markdown, attach } = compareMarkdown({
      scenes: ['popup'],
      evidenceDir,
      bodyDir,
      exists: () => true,
    });
    assert.strictEqual(
      markdown,
      [
        '#### 对比 1：popup（标准 N）',
        '',
        '修改前：（一句说明）',
        '',
        '![修改前：（说明）](../evidence/before/popup.png)',
        '',
        '修改后：（一句说明）',
        '',
        '![修改后：（说明）](../evidence/after/popup.png)',
      ].join('\n'),
    );
    assert.deepStrictEqual(attach, ['../evidence/before/popup.png', '../evidence/after/popup.png']);
  });

  it('numbers the comparisons and writes 无（原因） for a missing side', () => {
    const { markdown, attach } = compareMarkdown({
      scenes: ['popup', 'main-scrolled'],
      evidenceDir,
      bodyDir,
      exists: (path) => !path.includes('before'),
    });
    assert.ok(markdown.includes('#### 对比 2：main-scrolled（标准 N）'));
    assert.ok(markdown.includes('修改前：无（没有这张截图：main-scrolled.png）'));
    assert.deepStrictEqual(attach, [
      '../evidence/after/popup.png',
      '../evidence/after/main-scrolled.png',
    ]);
  });

  it('starts a path inside the body directory with ./, as gh expects', () => {
    const { attach } = compareMarkdown({
      scenes: ['popup'],
      evidenceDir: join(bodyDir, 'shots'),
      bodyDir,
      exists: () => true,
    });
    assert.strictEqual(attach[0], './shots/before/popup.png');
  });

  it('adds ./ to a folder whose name starts with a dot', () => {
    const { attach } = compareMarkdown({
      scenes: ['popup'],
      evidenceDir: resolve('/w/.work/evidence'),
      bodyDir: resolve('/w'),
      exists: () => true,
    });
    assert.strictEqual(attach[0], './.work/evidence/before/popup.png');
  });

  it('refuses screenshots on another drive', { skip: process.platform !== 'win32' }, () => {
    assert.throws(
      () =>
        compareMarkdown({
          scenes: ['popup'],
          evidenceDir: 'Y:\\evidence',
          bodyDir: 'Z:\\drafts',
          exists: () => true,
        }),
      /同一个盘/,
    );
  });
});

describe('parseCompareArgs', () => {
  it('defaults to the worktree folders .work/evidence and .work/drafts', () => {
    assert.deepStrictEqual(parseCompareArgs(['popup']), {
      scenes: ['popup'],
      evidenceDir: resolve('.work/evidence'),
      bodyDir: resolve('.work/drafts'),
    });
  });

  it('reads --evidence and --body-dir anywhere on the line', () => {
    const parsed = parseCompareArgs(['a', '--evidence', 'e', 'b', '--body-dir', 'd']);
    assert.deepStrictEqual(parsed, {
      scenes: ['a', 'b'],
      evidenceDir: resolve('e'),
      bodyDir: resolve('d'),
    });
  });

  each([[[]], [['--evidence']], [['popup', '--body-dir']]])('rejects %j', (args) => {
    assert.throws(() => parseCompareArgs(args));
  });
});

describe('linkImages', () => {
  it('wraps an uploaded image in a link to itself', () => {
    assert.strictEqual(
      linkImages(`![修改前：弹窗](${URL_A})`),
      `[![修改前：弹窗](${URL_A})](${URL_A})`,
    );
  });

  it('is idempotent: an image that is already a link stays as it is', () => {
    const once = linkImages(`![a](${URL_A})\n\n![b](${URL_B})`);
    assert.strictEqual(linkImages(once), once);
    assert.strictEqual(once, `[![a](${URL_A})](${URL_A})\n\n[![b](${URL_B})](${URL_B})`);
  });

  it('leaves images that are not GitHub attachments alone', () => {
    const text = '![本地](./x.png) ![外部](https://example.com/x.png)';
    assert.strictEqual(linkImages(text), text);
  });
});

describe('command line', () => {
  /** @type {string} */
  let dir;
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'evidence-md-'));
  });
  afterEach(() => rmSync(dir, { recursive: true, force: true }));

  it('compare: prints the fragment on stdout and the gh arguments on stderr', () => {
    mkdirSync(join(dir, 'evidence', 'after'), { recursive: true });
    writeFileSync(join(dir, 'evidence', 'after', 'popup.png'), '');
    const result = spawnSync(
      process.execPath,
      [SCRIPT, 'compare', 'popup', '--evidence', 'evidence', '--body-dir', 'drafts'],
      { cwd: dir, encoding: 'utf8' },
    );
    assert.strictEqual(result.status, 0);
    assert.ok(result.stdout.includes('修改前：无（没有这张截图：popup.png）'));
    assert.ok(result.stdout.includes('![修改后：（说明）](../evidence/after/popup.png)'));
    assert.ok(result.stderr.includes("--attach '../evidence/after/popup.png'"));
  });

  it('link: rewrites the body file in place', () => {
    const file = join(dir, 'body.md');
    writeFileSync(file, `前\n![a](${URL_A})\n`);
    assert.strictEqual(spawnSync(process.execPath, [SCRIPT, 'link', file]).status, 0);
    assert.strictEqual(readFileSync(file, 'utf8'), `前\n[![a](${URL_A})](${URL_A})\n`);
  });

  it('exits 2 with usage for an unknown command', () => {
    const result = spawnSync(process.execPath, [SCRIPT, 'unknown'], { encoding: 'utf8' });
    assert.strictEqual(result.status, 2);
    assert.match(result.stderr, /^Usage:/);
  });
});
