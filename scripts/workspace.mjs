// @ts-check
// One issue = one branch = one worktree next to the primary checkout (Wakarito ADR 0016, adopted by ADR 0003).
// The primary checkout stays on main and is never edited; all work happens in the issue's worktree.
//
//   node scripts/workspace.mjs start <issue> <type> <slug>   new branch and worktree from origin/main, its .work/
//                                                            scratch folders, then npm ci (and uv sync if the project has a pyproject.toml)
//   node scripts/workspace.mjs check <issue>                 exit 0 only inside that issue's worktree, on its branch
//   node scripts/workspace.mjs done <issue>                  after the PR is merged: remove the worktree and branch,
//                                                            then fast-forward the primary checkout
//
// For issue 41 of a repository at D:\src\albion-gather-lab, `start 41 chore worktree-guards` creates the
// branch chore/41-worktree-guards in D:\src\albion-gather-lab-41. Every command works from any worktree.
import { spawnSync } from 'node:child_process';
import { existsSync, lstatSync, mkdirSync, readdirSync, realpathSync, rmSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export const TYPES = ['feat', 'fix', 'docs', 'refactor', 'test', 'chore', 'build', 'ci', 'perf'];

/**
 * The worktree's scratch folders under `.work/`, which the root .gitignore excludes (Wakarito ADR 0032, adopted by ADR 0003):
 * screenshots before and after the change, and drafts of the PR body, commit messages and PR
 * comments. Ignored files do not stop `git worktree remove`, so they go away with the worktree.
 */
export const WORK_DIRS = ['evidence/before', 'evidence/after', 'drafts'];

/** A problem the user can fix; the message is shown as is. */
export class WorkspaceError extends Error {}

/**
 * @param {string} cwd
 * @param {string[]} args
 */
function git(cwd, args) {
  const result = spawnSync('git', args, { cwd, encoding: 'utf8' });
  return {
    ok: result.status === 0,
    status: result.status,
    stdout: (result.stdout ?? '').trim(),
    stderr: (result.stderr ?? '').trim(),
  };
}

/**
 * Like `git`, but a failure is an error.
 * @param {string} cwd
 * @param {string[]} args
 */
function mustGit(cwd, args) {
  const result = git(cwd, args);
  if (!result.ok) throw new WorkspaceError(`git ${args.join(' ')} 失败：\n${result.stderr}`);
  return result.stdout;
}

/** @param {string} path */
function canonical(path) {
  const full = existsSync(path) ? realpathSync.native(path) : resolve(path);
  return process.platform === 'win32' ? full.toLowerCase() : full;
}

/**
 * @param {string} a
 * @param {string} b
 */
const samePath = (a, b) => canonical(a) === canonical(b);

/**
 * @param {string} parent
 * @param {string} child
 */
function isInside(parent, child) {
  const path = relative(canonical(parent), canonical(child));
  return path === '' || (!path.startsWith('..') && !isAbsolute(path));
}

/**
 * The primary checkout: the directory that holds the repository's `.git` folder.
 * @param {string} cwd any directory inside the primary checkout or one of its worktrees
 */
export function primaryRoot(cwd) {
  const common = git(cwd, ['rev-parse', '--path-format=absolute', '--git-common-dir']);
  if (!common.ok) throw new WorkspaceError(`这里不是 Git 仓库：${cwd}`);
  if (basename(common.stdout) !== '.git') {
    throw new WorkspaceError(`不支持这种仓库布局（公共目录是 ${common.stdout}）`);
  }
  return resolve(dirname(common.stdout));
}

/** @param {string} issue */
function validIssue(issue) {
  if (!/^[1-9]\d*$/.test(issue)) throw new WorkspaceError(`Issue 编号要是正整数，实际是：${issue}`);
  return issue;
}

/**
 * @param {string} issue
 * @param {string} type
 * @param {string} slug
 */
export function branchName(issue, type, slug) {
  validIssue(issue);
  if (!TYPES.includes(type)) {
    throw new WorkspaceError(`类型要是 ${TYPES.join('、')} 之一，实际是：${type}`);
  }
  if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(slug)) {
    throw new WorkspaceError(
      `英文名只能用小写字母、数字和连字符，例如 popup-missing，实际是：${slug}`,
    );
  }
  return `${type}/${issue}-${slug}`;
}

/**
 * @param {string} primary
 * @param {string} issue
 */
export function worktreePath(primary, issue) {
  return join(dirname(primary), `${basename(primary)}-${validIssue(issue)}`);
}

/**
 * The issue a branch belongs to, read from its name: `chore/50-session-per-issue` is issue 50.
 * @param {string} branch
 * @returns {number | undefined} undefined when the name does not follow `<type>/<number>-<name>`
 */
export function issueOfBranch(branch) {
  const match = /^[a-z]+\/([1-9]\d*)-/.exec(branch);
  return match ? Number(match[1]) : undefined;
}

/**
 * @param {string} issue
 * @param {string} branch
 */
const belongsToIssue = (issue, branch) => issueOfBranch(branch) === Number(issue);

/**
 * @param {string} primary
 * @returns {{ path: string, branch: string | undefined }[]}
 */
export function listWorktrees(primary) {
  const blocks = mustGit(primary, ['worktree', 'list', '--porcelain']).split(/\n\n+/);
  return blocks.filter(Boolean).map((block) => {
    const path = /^worktree (.+)$/m.exec(block)?.[1] ?? '';
    const branch = /^branch refs\/heads\/(.+)$/m.exec(block)?.[1];
    return { path: resolve(path), branch };
  });
}

/**
 * Creates the branch and the worktree for an issue from the latest origin/main.
 * Checks everything first, so a refusal leaves the repository untouched.
 * @param {{ cwd: string, issue: string, type: string, slug: string, install?: boolean }} options
 * @returns {{ path: string, branch: string }}
 */
export function start({ cwd, issue, type, slug, install = true }) {
  const branch = branchName(issue, type, slug);
  const primary = primaryRoot(cwd);
  const path = worktreePath(primary, issue);

  // --prune: a branch that was deleted on the remote must not count as "the issue has a branch".
  mustGit(primary, ['fetch', '--quiet', '--prune', 'origin']);
  if (existsSync(path)) throw new WorkspaceError(`目录已经存在，没有改动任何东西：${path}`);
  const refs = mustGit(primary, [
    'for-each-ref',
    '--format=%(refname)',
    'refs/heads',
    'refs/remotes/origin',
  ]);
  const taken = refs
    .split('\n')
    .map((ref) => ref.replace(/^refs\/(heads|remotes\/origin)\//, ''))
    .find((name) => belongsToIssue(issue, name));
  if (taken) {
    throw new WorkspaceError(`Issue #${issue} 已经有分支 ${taken}，没有改动任何东西`);
  }

  // --no-track: the new branch must not get origin/main as its upstream, or a bare `git push`
  // could aim at main.
  mustGit(primary, ['worktree', 'add', '--quiet', '--no-track', '-b', branch, path, 'origin/main']);
  for (const dir of WORK_DIRS) mkdirSync(join(path, '.work', dir), { recursive: true });
  if (install) {
    // npm is a .cmd file on Windows and needs a shell; the command line is fixed text.
    const result = spawnSync('npm ci', { cwd: path, stdio: 'inherit', shell: true });
    if (result.status !== 0) {
      throw new WorkspaceError(`工作树已创建，但 npm ci 失败。请在 ${path} 里重新运行 npm ci`);
    }
    // The Python project (uv workspace) is optional: sync only when the worktree has one.
    if (existsSync(join(path, 'pyproject.toml'))) {
      const sync = spawnSync('uv sync', { cwd: path, stdio: 'inherit', shell: true });
      if (sync.status !== 0) {
        throw new WorkspaceError(`工作树已创建，但 uv sync 失败。请在 ${path} 里重新运行 uv sync`);
      }
    }
  }
  return { path, branch };
}

/**
 * Confirms that `cwd` is the worktree of the issue and still on the issue's branch.
 * Run it in the same command as `git commit` and `git push`: another session or the user may have
 * changed directory or branch since the last check.
 * @param {{ cwd: string, issue: string }} options
 * @returns {{ ok: boolean, message: string }}
 */
export function check({ cwd, issue }) {
  validIssue(issue);
  const top = git(cwd, ['rev-parse', '--show-toplevel']);
  if (!top.ok) return { ok: false, message: `这里不是 Git 仓库：${cwd}` };
  const expected = worktreePath(primaryRoot(cwd), issue);
  if (!samePath(top.stdout, expected)) {
    return {
      ok: false,
      message: `当前目录不是 Issue #${issue} 的工作树。\n  期望：${expected}\n  实际：${resolve(top.stdout)}`,
    };
  }
  const branch = git(cwd, ['symbolic-ref', '--quiet', '--short', 'HEAD']).stdout;
  if (!belongsToIssue(issue, branch)) {
    return {
      ok: false,
      message: `工作树 ${expected} 当前不在 Issue #${issue} 的分支上，实际是：${branch || '（游离的 HEAD）'}`,
    };
  }
  return { ok: true, message: `Issue #${issue}：${expected}（${branch}）` };
}

/**
 * Lists the merged pull requests of a branch with the GitHub CLI. A branch name can have more
 * than one (an issue reopened and its branch recreated).
 * @param {string} primary
 * @param {string} branch
 * @returns {{ number: number, headSha: string }[]}
 */
export function findMergedPrs(primary, branch) {
  const result = spawnSync(
    'gh',
    ['pr', 'list', '--head', branch, '--state', 'merged', '--json', 'number,headRefOid'],
    { cwd: primary, encoding: 'utf8' },
  );
  if (result.status !== 0) {
    throw new WorkspaceError(`查询 PR 失败（gh pr list）：\n${(result.stderr ?? '').trim()}`);
  }
  try {
    /** @type {{ number: number, headRefOid: string }[]} */
    const merged = JSON.parse(result.stdout);
    return merged.map((pr) => ({ number: pr.number, headSha: pr.headRefOid }));
  } catch {
    throw new WorkspaceError(`查询 PR 失败：gh pr list 的输出不是 JSON：\n${result.stdout}`);
  }
}

/**
 * Lists the files under a directory. Links (symbolic links and Windows junctions) are neither
 * followed nor counted: what they point at is not part of the directory.
 * @param {string} dir
 * @returns {string[]}
 */
function filesUnder(dir) {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    const stats = lstatSync(path);
    if (stats.isSymbolicLink()) return [];
    return stats.isDirectory() ? filesUnder(path) : [path];
  });
}

/**
 * Removes what `git worktree remove` left of a worktree directory. On Windows, Git reports
 * success but leaves every junction and its parent directories behind, and npm workspaces put
 * junctions into node_modules, so a removed worktree stays as an empty shell that blocks the next
 * `start` for the same issue. The shell is removed only when it holds no files; a link is removed
 * as a link, never through to its target.
 * @param {string} path
 * @param {(path: string, options: { recursive: boolean }) => void} [remove] injectable for tests,
 *   because a directory held open by another process cannot be simulated on every platform
 * @returns {{ files: string[], error?: string }} `files` are the files still inside, in which case
 *   nothing was removed; `error` is the system's reason when the directory could not be read or
 *   removed, typically because another process (such as an open session) uses it as its working
 *   directory
 */
export function removeLeftovers(path, remove = rmSync) {
  if (!existsSync(path)) return { files: [] };
  try {
    const files = filesUnder(path);
    if (files.length === 0) remove(path, { recursive: true });
    return { files };
  } catch (error) {
    // The worktree is already gone from Git; the caller must still delete the branch and sync.
    return { files: [], error: error instanceof Error ? error.message : String(error) };
  }
}

/**
 * After the pull request is merged: removes the issue's worktree and local branch, then
 * fast-forwards the primary checkout. Refuses whenever work could be lost.
 * @param {{
 *   cwd: string,
 *   issue: string,
 *   mergedPrs?: (primary: string, branch: string) => { number: number, headSha: string }[],
 * }} options
 * @returns {{
 *   path: string,
 *   branch: string,
 *   pr: number,
 *   headSha: string,
 *   behind: number,
 *   primary: string,
 *   synced: boolean,
 *   leftover: string[],
 *   removeError?: string | undefined,
 * }} `headSha` is the pull request's head when it was merged; `behind` counts the commits on its
 *   first-parent line that the local branch never pulled (typically the merge commit of
 *   "Update branch"), normally 0.
 *   `leftover` lists files that are still in the worktree directory; normally it is empty.
 *   `removeError` is why the directory itself could not be removed (e.g. in use by a process)
 */
export function done({ cwd, issue, mergedPrs = findMergedPrs }) {
  validIssue(issue);
  const primary = primaryRoot(cwd);
  const path = worktreePath(primary, issue);
  const worktree = listWorktrees(primary).find((entry) => samePath(entry.path, path));
  if (!worktree) throw new WorkspaceError(`没有找到 Issue #${issue} 的工作树：${path}`);
  if (isInside(path, cwd)) {
    throw new WorkspaceError(`不能在要删除的工作树里运行。请先进入主目录：${primary}`);
  }
  const branch = worktree.branch;
  if (!branch || !belongsToIssue(issue, branch)) {
    throw new WorkspaceError(
      `工作树 ${path} 不在 Issue #${issue} 的分支上，实际是：${branch ?? '（游离的 HEAD）'}`,
    );
  }
  const changes = mustGit(path, ['status', '--porcelain']);
  if (changes) {
    const count = changes.split('\n').length;
    throw new WorkspaceError(`工作树里还有 ${count} 个未提交的改动，没有删除：${path}`);
  }
  const merged = mergedPrs(primary, branch);
  if (merged.length === 0) {
    throw new WorkspaceError(`分支 ${branch} 还没有已合并的 PR，没有删除任何东西`);
  }
  const tip = mustGit(path, ['rev-parse', 'HEAD']);
  const { pr, behind } = containingPr(primary, branch, tip, merged);

  const removed = git(primary, ['worktree', 'remove', path]);
  if (!removed.ok) {
    throw new WorkspaceError(
      [
        `删除工作树失败，分支还在：${path}`,
        removed.stderr,
        '请先归档以这个目录为工作目录的 Claude 会话，并关闭正在使用它的程序（开发模式的应用、终端、编辑器）后重试。',
        `如果目录已经被删掉一部分，重试会报“有未提交的改动”。PR #${pr.number} 已确认合并，这时可以手动运行：`,
        `  git worktree remove --force "${path}"`,
        `  git branch -D ${branch}`,
      ].join('\n'),
    );
  }
  const { files: leftover, error: removeError } = removeLeftovers(path);
  mustGit(primary, ['branch', '-D', branch]);

  // Bring the primary checkout up to date, but only in its normal state: on main and clean.
  mustGit(primary, ['fetch', '--quiet', '--prune', 'origin']);
  const onMain = git(primary, ['symbolic-ref', '--quiet', '--short', 'HEAD']).stdout === 'main';
  const clean = mustGit(primary, ['status', '--porcelain']) === '';
  const synced =
    onMain && clean && git(primary, ['merge', '--quiet', '--ff-only', 'origin/main']).ok;
  return {
    path,
    branch,
    pr: pr.number,
    headSha: pr.headSha,
    behind,
    primary,
    synced,
    leftover,
    removeError,
  };
}

/**
 * Finds the merged pull request that holds every commit of the local branch. The branch tip is
 * usually the pull request's head itself; after "Update branch" on GitHub the head is a merge
 * commit the worktree never pulled, and the tip is one of its ancestors. Anything else means local
 * commits that the pull request does not have.
 *
 * The head of a merged pull request is fetched from `refs/pull/<number>/head`: GitHub deletes the
 * branch on merge, so a plain fetch no longer brings it. A failed fetch is a refusal, never a pass.
 * @param {string} primary
 * @param {string} branch
 * @param {string} tip
 * @param {{ number: number, headSha: string }[]} merged
 * @returns {{ pr: { number: number, headSha: string }, behind: number }} `behind` counts the
 *   commits on the pull request's first-parent line that the local branch does not have
 */
function containingPr(primary, branch, tip, merged) {
  const exact = merged.find((candidate) => candidate.headSha === tip);
  if (exact) return { pr: exact, behind: 0 };

  for (const candidate of merged) {
    const fetched = git(primary, ['fetch', '--quiet', 'origin', `pull/${candidate.number}/head`]);
    if (!fetched.ok) {
      throw new WorkspaceError(
        [
          `无法取回 PR #${candidate.number} 的最新提交（git fetch origin pull/${candidate.number}/head 失败），`,
          `判断不了分支 ${branch} 的提交是否都已进了 PR，没有删除任何东西。请检查网络后重试：`,
          fetched.stderr,
        ].join('\n'),
      );
    }
    const ancestor = git(primary, ['merge-base', '--is-ancestor', tip, candidate.headSha]);
    if (ancestor.ok) {
      // Count along the pull request's own line only: the merge commit of "Update branch" has the
      // branch as its first parent, and the main commits it brings in are not commits of the branch.
      const count = mustGit(primary, [
        'rev-list',
        '--count',
        '--first-parent',
        `${tip}..${candidate.headSha}`,
      ]);
      return { pr: candidate, behind: Number(count) };
    }
    // Exit code 1 means "not an ancestor"; anything else is an error such as a missing object.
    if (ancestor.status !== 1) {
      throw new WorkspaceError(
        `判断提交关系失败（git merge-base --is-ancestor ${tip.slice(0, 7)} ${candidate.headSha.slice(0, 7)}），没有删除任何东西：\n${ancestor.stderr}`,
      );
    }
  }

  const extra = merged.map((candidate) => {
    const count = mustGit(primary, ['rev-list', '--count', `${candidate.headSha}..${tip}`]);
    return `有 ${count} 个提交不在 PR #${candidate.number} 里`;
  });
  throw new WorkspaceError(
    `分支 ${branch} 的最新提交 ${tip.slice(0, 7)} ${extra.join('、')}：合并之后还有新的提交，没有删除任何东西`,
  );
}

/**
 * Builds the note for a branch that `done` removed while it was behind its pull request's head.
 * @param {{ pr: number, headSha: string, behind: number }} result
 * @returns {string | null} null when the branch was at the head
 */
export function behindReport({ pr, headSha, behind }) {
  if (behind === 0) return null;
  return [
    `注意：本地分支落后于 PR #${pr} 合并时的最新提交 ${headSha.slice(0, 7)} 共 ${behind} 个提交（通常是 Update branch 生成的合并提交）。`,
    '本地的提交都已进了 PR，所以照常删除；但验收时工作树可能没有同步到 PR 的最新提交。',
  ].join('\n');
}

/**
 * Builds the message for a worktree directory that `done` could not remove completely.
 * @param {{ path: string, leftover: string[], removeError?: string | undefined }} result
 * @returns {string | null} null when the directory is gone
 */
export function leftoverReport({ path, leftover, removeError }) {
  if (removeError) {
    return [
      `目录没有删掉：${path}`,
      `系统给出的原因：${removeError}`,
      '目录很可能被占用：先归档（或关闭）以这个目录为工作目录的 Claude 会话，再关闭在里面运行的终端和程序，',
      '然后手动删除这个目录。',
    ].join('\n');
  }
  if (leftover.length === 0) return null;
  const shown = leftover.slice(0, 10).map((file) => `  ${file}`);
  const more = leftover.length > shown.length ? ['  ……'] : [];
  return [
    `目录没有删干净：${path} 里还有 ${leftover.length} 项，脚本没有删除它们：`,
    ...shown,
    ...more,
    '请关闭正在使用这个目录的程序，确认不需要这些文件后，手动删除这个目录。',
  ].join('\n');
}

const USAGE = `Usage:
  node scripts/workspace.mjs start <issue> <type> <slug>
  node scripts/workspace.mjs check <issue>
  node scripts/workspace.mjs done <issue>`;

function main() {
  const [command, issue, type, slug] = process.argv.slice(2);
  const cwd = process.cwd();
  try {
    if (command === 'start' && issue && type && slug) {
      const created = start({ cwd, issue, type, slug });
      console.log(`已创建工作树：${created.path}（分支 ${created.branch}）`);
      console.log('之后的编辑、提交、验证和验收都在这个目录里进行。');
    } else if (command === 'check' && issue) {
      const result = check({ cwd, issue });
      (result.ok ? console.log : console.error)(result.message);
      process.exitCode = result.ok ? 0 : 1;
    } else if (command === 'done' && issue) {
      const result = done({ cwd, issue });
      console.log(`PR #${result.pr} 已合并：已删除工作树 ${result.path} 和分支 ${result.branch}`);
      const behind = behindReport(result);
      if (behind) console.log(behind);
      console.log(
        result.synced
          ? `主目录已同步到最新的 main：${result.primary}`
          : `主目录没有同步（不在 main 上、有未提交的改动，或无法快进）：${result.primary}`,
      );
      const report = leftoverReport(result);
      if (report) {
        console.error(report);
        process.exitCode = 1;
      }
    } else {
      console.error(USAGE);
      process.exitCode = 2;
    }
  } catch (error) {
    if (!(error instanceof WorkspaceError)) throw error;
    console.error(error.message);
    process.exitCode = 1;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
