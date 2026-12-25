// @ts-check
// Runs every real-frame test on this machine (Issue #148): `npm run test:real`.
//
// The `*_real.py` tests replay local recordings, datasets and models from AGL_DATA_ROOT. CI has
// none of them and skips these tests, and `npm run verify` skips the ones that need an optional
// dependency group, so this is the only command that runs them all. It
//   - finds the files by name, so a new real-frame test is included without a list to update;
//   - installs the optional groups they use, those of GROUPS that pyproject.toml defines;
//   - runs one pytest per file, a few at a time (the recordings are on a hard disk);
//   - fails when the data is missing or a test is skipped (`--require-real`, conftest.py), because
//     a skipped test proves nothing.
//
// Do not run it at the same time as `npm run verify` in the same worktree: that one's `uv sync`
// removes the optional groups from the shared .venv. Run only one at a time on the machine: the
// baseline evaluation rebuilds a label cache inside AGL_DATA_ROOT, which all worktrees share.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, globSync, readFileSync, statSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const PATTERNS = ['packages/*/tests/**/*_real.py', 'tests/**/*_real.py'];
/** Not every group: a later one may clash with these, such as the GPU build of ONNX Runtime. */
const GROUPS = ['detect', 'ocr'];
/** The recordings are on a hard disk and two of the files load a model onto the GPU. */
const PARALLEL = 3;

/**
 * @param {string} root
 * @returns {string[]} repository-relative paths with forward slashes, sorted
 */
export function realTestFiles(root) {
  return globSync(PATTERNS, { cwd: root })
    .map((path) => path.replaceAll('\\', '/'))
    .sort();
}

/**
 * The groups of `wanted` that the `[dependency-groups]` table defines.
 * @param {string} pyproject the text of pyproject.toml
 * @param {string[]} [wanted]
 * @returns {string[]}
 */
export function definedGroups(pyproject, wanted = GROUPS) {
  const table = /^\[dependency-groups\][ \t]*\r?$([\s\S]*?)(?=^\[|(?![\s\S]))/m.exec(pyproject);
  const body = table?.[1] ?? '';
  return wanted.filter((name) => new RegExp(`^${name}\\s*=`, 'm').test(body));
}

/**
 * @param {string | undefined} dataRoot the value of AGL_DATA_ROOT
 * @returns {string | undefined} what is missing, or undefined when the data directory is there
 */
export function missingData(dataRoot) {
  if (!dataRoot) return '没有设置环境变量 AGL_DATA_ROOT（录像、数据集和模型所在的目录，ADR 0006）';
  if (!existsSync(dataRoot) || !statSync(dataRoot).isDirectory()) {
    return `AGL_DATA_ROOT 指向的目录不存在：${dataRoot}（盘没有接上？）`;
  }
  return undefined;
}

/**
 * Runs the jobs with at most `limit` at a time and keeps their order in the result.
 * @template T, R
 * @param {T[]} items
 * @param {number} limit
 * @param {(item: T) => Promise<R>} job
 * @returns {Promise<R[]>}
 */
export async function pool(items, limit, job) {
  /** @type {R[]} */
  const results = new Array(items.length);
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const index = next;
      next += 1;
      results[index] = await job(/** @type {T} */ (items[index]));
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return results;
}

/**
 * @param {string} output what pytest printed
 * @returns {string} its last line, such as `9 passed in 120.00s`, without the `=` rule
 */
export function lastLine(output) {
  const lines = output.split(/\r?\n/).filter((line) => line.trim() !== '');
  return (lines.at(-1) ?? '（没有输出）').replace(/^=+ | =+$/g, '');
}

/**
 * @param {string} file
 * @returns {Promise<{ file: string, ok: boolean, output: string, seconds: number }>}
 */
function runFile(file) {
  const started = performance.now();
  return new Promise((done) => {
    // --no-sync: the groups are installed once, before the first test starts.
    const child = spawn('uv', ['run', '--no-sync', 'pytest', '--require-real', file], {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    });
    let output = '';
    const add = (/** @type {Buffer} */ chunk) => (output += chunk.toString('utf8'));
    child.stdout.on('data', add);
    child.stderr.on('data', add);
    const finish = (/** @type {boolean} */ ok) =>
      done({ file, ok, output, seconds: (performance.now() - started) / 1000 });
    child.on('error', (error) => {
      output += String(error);
      finish(false);
    });
    child.on('close', (code) => {
      finish(code === 0);
    });
  });
}

async function main() {
  const missing = missingData(process.env['AGL_DATA_ROOT']);
  if (missing) throw new Error(missing);
  const files = realTestFiles(ROOT);
  if (files.length === 0) throw new Error(`没有找到真实画面测试（${PATTERNS.join('、')}）`);

  const groups = definedGroups(readFileSync(resolve(ROOT, 'pyproject.toml'), 'utf8'));
  console.log(
    `依赖组：${groups.join('、') || '无'}；${files.length} 个文件，同时跑 ${PARALLEL} 个`,
  );
  const started = performance.now();
  const sync = spawnSync(
    'uv',
    ['sync', '--locked', '--quiet', ...groups.flatMap((name) => ['--group', name])],
    { cwd: ROOT, stdio: 'inherit' },
  );
  if (sync.status !== 0) throw new Error('uv sync 失败，没有运行测试');

  const results = await pool(files, PARALLEL, async (file) => {
    const result = await runFile(file);
    const mark = result.ok ? '通过' : '失败';
    console.log(`${mark}  ${file}  ${result.seconds.toFixed(0)} s  ${lastLine(result.output)}`);
    return result;
  });
  const failed = results.filter((result) => !result.ok);
  for (const { file, output } of failed) console.log(`\n===== ${file} =====\n${output}`);
  const seconds = ((performance.now() - started) / 1000).toFixed(0);
  console.log(
    failed.length === 0
      ? `真实画面测试全部通过：${files.length} 个文件，${seconds} 秒`
      : `真实画面测试失败：${files.length} 个文件里有 ${failed.length} 个，${seconds} 秒（跳过也算失败）`,
  );
  if (failed.length > 0) process.exitCode = 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((error) => {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 2;
  });
}
