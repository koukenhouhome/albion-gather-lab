import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { after, afterEach, before, beforeEach, describe, it as nodeIt, mock } from 'node:test';
import {
  WORK_DIRS,
  WorkspaceError,
  behindReport,
  branchName,
  check,
  done,
  listWorktrees,
  primaryRoot,
  leftoverReport,
  removeLeftovers,
  start,
  worktreePath,
} from './workspace.mjs';

// Starting Git is slow on Windows: every test gets the 30 s budget that the old test config gave.
const it = (/** @type {string} */ name, /** @type {() => void} */ fn) =>
  nodeIt(name, { timeout: 30_000 }, fn);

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

const SCRIPT = fileURLToPath(new URL('./workspace.mjs', import.meta.url));

/**
 * @param {string} cwd
 * @param {...string} args
 */
function git(cwd, ...args) {
  const result = spawnSync('git', args, { cwd, encoding: 'utf8' });
  if (result.status !== 0) throw new Error(`git ${args.join(' ')}: ${result.stderr}`);
  return result.stdout.trim();
}

/**
 * @param {string} cwd
 * @param {string} ref
 */
const exists = (cwd, ref) =>
  spawnSync('git', ['rev-parse', '--verify', '--quiet', ref], { cwd }).status === 0;

/** @type {string} */
let root;
/** @type {string} */
let primary;
/** @type {string} */
let remote;

/**
 * @param {string} cwd
 * @param {string} name
 */
function commitFile(cwd, name) {
  writeFileSync(join(cwd, name), `${name}\n`);
  git(cwd, 'add', name);
  git(cwd, 'commit', '--quiet', '-m', `add ${name}`);
  return git(cwd, 'rev-parse', 'HEAD');
}

// A primary checkout on main with one commit, pushed to a bare "origin" next to it. Built once and
// copied for each test; the remote URL is relative, so every copy points at its own origin.
/** @type {string} */
let template;
before(() => {
  template = mkdtempSync(join(tmpdir(), 'workspace-template-'));
  const repo = join(template, 'repo');
  git(template, 'init', '--quiet', '--bare', '-b', 'main', 'remote.git');
  git(template, 'init', '--quiet', '-b', 'main', 'repo');
  git(repo, 'config', 'user.name', 'Test');
  git(repo, 'config', 'user.email', 'test@example.com');
  git(repo, 'config', 'commit.gpgsign', 'false');
  git(repo, 'remote', 'add', 'origin', '../remote.git');
  commitFile(repo, 'README.md');
  git(repo, 'push', '--quiet', '-u', 'origin', 'main');
});
after(() => rmSync(template, { recursive: true, force: true }));

beforeEach(() => {
  // Git reports real paths, and the macOS temp folder sits behind a symlink (/var -> /private/var).
  root = realpathSync(mkdtempSync(join(tmpdir(), 'workspace-')));
  cpSync(template, root, { recursive: true });
  primary = join(root, 'repo');
  remote = join(root, 'remote.git');
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

const startIssue = (issue = '7', slug = 'example') =>
  start({ cwd: primary, issue, type: 'chore', slug, install: false });

/** Publishes a commit to origin/main without the primary checkout knowing about it. */
function advanceRemoteMain() {
  const other = join(root, 'other');
  git(root, 'clone', '--quiet', remote, other);
  git(other, 'config', 'user.name', 'Test');
  git(other, 'config', 'user.email', 'test@example.com');
  git(other, 'config', 'commit.gpgsign', 'false');
  const sha = commitFile(other, 'new.txt');
  git(other, 'push', '--quiet', 'origin', 'main');
  return sha;
}

describe('names and paths', () => {
  it('builds the branch name from type, issue and slug', () => {
    assert.strictEqual(branchName('41', 'chore', 'worktree-guards'), 'chore/41-worktree-guards');
  });

  each([
    ['0', 'chore', 'x'],
    ['4a', 'chore', 'x'],
    ['41', 'feature', 'x'],
    ['41', 'chore', 'Upper'],
    ['41', 'chore', 'two words'],
    ['41', 'chore', '-leading'],
  ])('rejects issue %s, type %s, slug %s', (issue, type, slug) => {
    assert.throws(() => branchName(issue, type, slug), WorkspaceError);
  });

  it('puts the worktree next to the primary checkout', () => {
    assert.strictEqual(worktreePath(join(root, 'repo'), '41'), join(root, 'repo-41'));
  });

  it('finds the primary checkout from inside a worktree', () => {
    const { path } = startIssue();
    assert.deepStrictEqual(
      listWorktrees(primaryRoot(path)).map((entry) => entry.branch),
      ['main', 'chore/7-example'],
    );
  });
});

describe('start', () => {
  it('creates the branch and the worktree from origin/main, without an upstream', () => {
    const { path, branch } = startIssue();
    assert.strictEqual(path, join(root, 'repo-7'));
    assert.strictEqual(branch, 'chore/7-example');
    assert.strictEqual(git(path, 'symbolic-ref', '--short', 'HEAD'), 'chore/7-example');
    assert.strictEqual(git(path, 'rev-parse', 'HEAD'), git(primary, 'rev-parse', 'origin/main'));
    assert.strictEqual(exists(path, 'chore/7-example@{upstream}'), false);
  });

  it('fetches first, so the branch starts from the latest origin/main, not the local main', () => {
    const latest = advanceRemoteMain();
    const { path } = startIssue();
    assert.strictEqual(git(path, 'rev-parse', 'HEAD'), latest);
    assert.notStrictEqual(git(primary, 'rev-parse', 'main'), latest);
  });

  it('leaves the primary checkout on main', () => {
    startIssue();
    assert.strictEqual(git(primary, 'symbolic-ref', '--short', 'HEAD'), 'main');
  });

  it('refuses when the directory exists, and creates no branch', () => {
    mkdirSync(join(root, 'repo-7'));
    assert.throws(() => startIssue(), /目录已经存在/);
    assert.strictEqual(exists(primary, 'refs/heads/chore/7-example'), false);
  });

  it('refuses when the issue already has a branch, and creates no directory', () => {
    git(primary, 'branch', 'fix/7-earlier-attempt');
    assert.throws(() => startIssue(), /已经有分支 fix\/7-earlier-attempt/);
    assert.strictEqual(existsSync(join(root, 'repo-7')), false);
  });

  it('ignores a remote branch that no longer exists on the remote', () => {
    git(primary, 'push', '--quiet', 'origin', 'main:fix/7-earlier-attempt');
    git(primary, 'fetch', '--quiet', 'origin');
    git(remote, 'branch', '-D', 'fix/7-earlier-attempt');
    assert.strictEqual(startIssue().branch, 'chore/7-example');
  });

  it('does not confuse issue 7 with issue 70', () => {
    git(primary, 'branch', 'fix/70-other');
    assert.strictEqual(startIssue().branch, 'chore/7-example');
  });

  it('creates the .work scratch folders for screenshots and drafts (Wakarito ADR 0032)', () => {
    const { path } = startIssue();
    assert.deepStrictEqual(WORK_DIRS, ['evidence/before', 'evidence/after', 'drafts']);
    for (const dir of WORK_DIRS) assert.strictEqual(existsSync(join(path, '.work', dir)), true);
    // Empty folders are invisible to Git, so a fresh worktree is still clean.
    assert.strictEqual(git(path, 'status', '--porcelain'), '');
  });

  it('can run from inside another worktree', () => {
    const first = startIssue('7');
    const second = start({
      cwd: first.path,
      issue: '8',
      type: 'fix',
      slug: 'other',
      install: false,
    });
    assert.strictEqual(second.path, join(root, 'repo-8'));
  });
});

describe('check', () => {
  it('passes inside the worktree of the issue, also from a subdirectory', () => {
    const { path } = startIssue();
    mkdirSync(join(path, 'sub'));
    assert.strictEqual(check({ cwd: path, issue: '7' }).ok, true);
    assert.strictEqual(check({ cwd: join(path, 'sub'), issue: '7' }).ok, true);
  });

  it('fails in the primary checkout', () => {
    startIssue();
    const result = check({ cwd: primary, issue: '7' });
    assert.strictEqual(result.ok, false);
    assert.ok(result.message.includes('不是 Issue #7 的工作树'));
  });

  it("fails inside another issue's worktree", () => {
    startIssue('7');
    const other = startIssue('8', 'other');
    assert.strictEqual(check({ cwd: other.path, issue: '7' }).ok, false);
  });

  it('fails when the worktree was switched to another branch', () => {
    const { path } = startIssue();
    git(path, 'switch', '--quiet', '-c', 'chore/9-something-else');
    const result = check({ cwd: path, issue: '7' });
    assert.strictEqual(result.ok, false);
    assert.ok(result.message.includes('chore/9-something-else'));
  });
});

describe('done', () => {
  /** A worktree with one pushed commit, as it is when its pull request gets merged. */
  function pushedIssue() {
    const { path, branch } = startIssue();
    const tip = commitFile(path, 'feature.txt');
    git(path, 'push', '--quiet', '-u', 'origin', branch);
    return { path, branch, tip };
  }
  const merged = (/** @type {string} */ headSha) => () => [{ number: 12, headSha }];
  /** Publishes a commit as pull request 12's head, the ref GitHub keeps after the branch is deleted. */
  const publishPullHead = (/** @type {string} */ sha) =>
    git(primary, 'push', '--quiet', 'origin', `${sha}:refs/pull/12/head`);
  /**
   * Does what "Update branch" on GitHub does: merges the latest main into the pull request on the
   * server. The merge commit exists only on origin (as refs/pull/12/head), so the primary checkout
   * and the worktree do not have it, just like a worktree that was not pulled after the update.
   * @param {string} branch
   */
  function updateBranchOnGitHub(branch) {
    advanceRemoteMain();
    const other = join(root, 'other');
    git(other, 'fetch', '--quiet', 'origin', branch);
    git(other, 'switch', '--quiet', '-c', 'pull-12', 'FETCH_HEAD');
    git(
      other,
      'merge',
      '--quiet',
      '--no-ff',
      '-m',
      'Merge branch main into the pull request',
      'main',
    );
    const head = git(other, 'rev-parse', 'HEAD');
    git(other, 'push', '--quiet', 'origin', `${head}:refs/pull/12/head`);
    return head;
  }
  const notMerged = () => [];
  const stillThere = (/** @type {{ path: string, branch: string }} */ issue) =>
    existsSync(issue.path) && exists(primary, `refs/heads/${issue.branch}`);

  it('removes the worktree and the branch, and fast-forwards the primary checkout', () => {
    const issue = pushedIssue();
    const latest = advanceRemoteMain();
    const result = done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip) });
    assert.partialDeepStrictEqual(result, { branch: 'chore/7-example', pr: 12, synced: true });
    assert.strictEqual(existsSync(issue.path), false);
    assert.strictEqual(exists(primary, 'refs/heads/chore/7-example'), false);
    assert.strictEqual(git(primary, 'rev-parse', 'main'), latest);
  });

  it('removes the worktree together with the ignored screenshots and drafts in .work', () => {
    // The repository's .gitignore has .work/; the test repository ignores it the same way.
    writeFileSync(join(primary, '.git', 'info', 'exclude'), '.work/\n');
    const issue = pushedIssue();
    writeFileSync(join(issue.path, '.work', 'evidence', 'after', 'popup.png'), 'png\n');
    writeFileSync(join(issue.path, '.work', 'drafts', 'pr-body.md'), 'draft\n');
    const result = done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip) });
    assert.strictEqual(existsSync(issue.path), false);
    assert.deepStrictEqual(result.leftover, []);
  });

  it('refuses while the pull request is not merged', () => {
    const issue = pushedIssue();
    assert.throws(
      () => done({ cwd: primary, issue: '7', mergedPrs: notMerged }),
      /还没有已合并的 PR/,
    );
    assert.strictEqual(stillThere(issue), true);
  });

  it('refuses when the worktree has uncommitted changes', () => {
    const issue = pushedIssue();
    writeFileSync(join(issue.path, 'draft.txt'), 'not committed\n');
    assert.throws(
      () => done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip) }),
      /1 个未提交的改动/,
    );
    assert.strictEqual(stillThere(issue), true);
  });

  it('refuses when the branch has commits made after the pull request', () => {
    const issue = pushedIssue();
    publishPullHead(issue.tip);
    commitFile(issue.path, 'late.txt');
    assert.throws(
      () => done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip) }),
      /有 1 个提交不在 PR #12 里：合并之后还有新的提交/,
    );
    assert.strictEqual(stillThere(issue), true);
  });

  it('removes the branch when it is only behind the head of the pull request (Update branch not pulled)', () => {
    const issue = pushedIssue();
    const head = updateBranchOnGitHub(issue.branch);
    assert.strictEqual(exists(primary, `${head}^{commit}`), false);
    const result = done({ cwd: primary, issue: '7', mergedPrs: merged(head) });
    assert.partialDeepStrictEqual(result, { pr: 12, headSha: head, behind: 1 });
    assert.strictEqual(existsSync(issue.path), false);
    assert.strictEqual(exists(primary, `refs/heads/${issue.branch}`), false);
  });

  it('refuses when the branch is behind the pull request and also has commits of its own', () => {
    const issue = pushedIssue();
    const head = updateBranchOnGitHub(issue.branch);
    commitFile(issue.path, 'late.txt');
    assert.throws(
      () => done({ cwd: primary, issue: '7', mergedPrs: merged(head) }),
      /有 1 个提交不在 PR #12 里：合并之后还有新的提交/,
    );
    assert.strictEqual(stillThere(issue), true);
  });

  it('refuses, deleting nothing, when the head of the pull request cannot be fetched', () => {
    const issue = pushedIssue();
    const head = updateBranchOnGitHub(issue.branch);
    // As if offline: origin cannot be reached.
    git(primary, 'remote', 'set-url', 'origin', join(root, 'unreachable.git'));
    assert.throws(
      () => done({ cwd: primary, issue: '7', mergedPrs: merged(head) }),
      /无法取回 PR #12 的最新提交（git fetch origin pull\/12\/head 失败）/,
    );
    assert.strictEqual(stillThere(issue), true);
  });

  it('finds the right pull request when the branch name has more than one merged', () => {
    const issue = pushedIssue();
    const both = () => [
      { number: 5, headSha: '0'.repeat(40) },
      { number: 12, headSha: issue.tip },
    ];
    assert.strictEqual(done({ cwd: primary, issue: '7', mergedPrs: both }).pr, 12);
  });

  describe('with directory links in the worktree, as npm workspaces create in node_modules', () => {
    // On Windows these links are junctions, and `git worktree remove` reports success while
    // leaving every junction and its parent directories behind (Wakarito #44).
    /** @param {string} target the directory the link in node_modules/@demo/core points at */
    function issueWithLink(target = 'inside') {
      writeFileSync(join(primary, '.git', 'info', 'exclude'), 'node_modules/\n');
      const { path, branch } = startIssue();
      mkdirSync(join(path, 'packages', 'core'), { recursive: true });
      const tip = commitFile(path, 'packages/core/index.txt');
      git(path, 'push', '--quiet', '-u', 'origin', branch);
      const outside = join(root, 'outside');
      mkdirSync(outside);
      writeFileSync(join(outside, 'keep.txt'), 'not part of the worktree\n');
      mkdirSync(join(path, 'node_modules', '@demo'), { recursive: true });
      symlinkSync(
        target === 'inside' ? join(path, 'packages', 'core') : outside,
        join(path, 'node_modules', '@demo', 'core'),
        'junction',
      );
      writeFileSync(join(path, 'node_modules', 'ignored.txt'), 'ignored by Git\n');
      return { path, branch, tip, outside };
    }

    it('leaves no directory behind', () => {
      const issue = issueWithLink();
      const result = done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip) });
      assert.strictEqual(existsSync(issue.path), false);
      assert.deepStrictEqual(result.leftover, []);
    });

    it('removes a link without touching the directory it points at', () => {
      const issue = issueWithLink('outside');
      done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip) });
      assert.strictEqual(existsSync(issue.path), false);
      assert.ok(readFileSync(join(issue.outside, 'keep.txt'), 'utf8').includes('not part of'));
    });
  });

  it('refuses to run from inside the worktree it would delete', () => {
    const issue = pushedIssue();
    assert.throws(
      () => done({ cwd: issue.path, issue: '7', mergedPrs: merged(issue.tip) }),
      /请先进入主目录/,
    );
    assert.strictEqual(stillThere(issue), true);
  });

  it('refuses when the issue has no worktree', () => {
    assert.throws(() => done({ cwd: primary, issue: '7', mergedPrs: notMerged }), /没有找到/);
  });

  it('does not touch a primary checkout that is not on main', () => {
    const issue = pushedIssue();
    advanceRemoteMain();
    git(primary, 'switch', '--quiet', '-c', 'chore/99-stray');
    const before = git(primary, 'rev-parse', 'HEAD');
    const result = done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip) });
    assert.strictEqual(result.synced, false);
    assert.strictEqual(git(primary, 'rev-parse', 'HEAD'), before);
  });
});

describe('removeLeftovers', () => {
  it('removes a directory that holds only empty directories', () => {
    const dir = join(root, 'shell');
    mkdirSync(join(dir, 'node_modules', '@demo'), { recursive: true });
    assert.deepStrictEqual(removeLeftovers(dir), { files: [] });
    assert.strictEqual(existsSync(dir), false);
  });

  it('keeps a directory that still holds a file, and lists the file', () => {
    const dir = join(root, 'shell');
    mkdirSync(join(dir, 'node_modules'), { recursive: true });
    writeFileSync(join(dir, 'node_modules', 'locked.dll'), 'still here\n');
    assert.deepStrictEqual(removeLeftovers(dir), {
      files: [join(dir, 'node_modules', 'locked.dll')],
    });
    assert.strictEqual(existsSync(join(dir, 'node_modules', 'locked.dll')), true);
  });

  it('does nothing when the directory is already gone', () => {
    assert.deepStrictEqual(removeLeftovers(join(root, 'never-existed')), { files: [] });
  });

  it('reports the real reason when the directory cannot be removed', () => {
    const dir = join(root, 'shell');
    mkdirSync(dir);
    const busy = () => {
      throw new Error("EBUSY: resource busy or locked, rmdir 'shell'");
    };
    assert.deepStrictEqual(removeLeftovers(dir, busy), {
      files: [],
      error: "EBUSY: resource busy or locked, rmdir 'shell'",
    });
  });

  it('does not call remove while files are still inside', () => {
    const dir = join(root, 'shell');
    mkdirSync(dir);
    writeFileSync(join(dir, 'a.txt'), 'x\n');
    const remove = mock.fn();
    assert.deepStrictEqual(removeLeftovers(dir, remove).files, [join(dir, 'a.txt')]);
    assert.strictEqual(remove.mock.callCount(), 0);
  });
});

describe('behindReport', () => {
  it('is null when the branch was at the head of the pull request', () => {
    assert.strictEqual(behindReport({ pr: 12, headSha: 'a'.repeat(40), behind: 0 }), null);
  });

  it('says how far behind the branch was and that acceptance may have missed it', () => {
    const report = behindReport({ pr: 20, headSha: `9702696${'0'.repeat(33)}`, behind: 1 });
    assert.ok(report?.includes('落后于 PR #20 合并时的最新提交 9702696 共 1 个提交'));
    assert.ok(report?.includes('Update branch'));
    assert.ok(report?.includes('验收时工作树可能没有同步'));
  });
});

describe('leftoverReport', () => {
  const path = join(tmpdir(), 'agl-wt-example');

  it('is null when the directory is gone', () => {
    assert.strictEqual(leftoverReport({ path, leftover: [] }), null);
  });

  it('gives the system reason and says the directory is probably in use', () => {
    const report = leftoverReport({ path, leftover: [], removeError: 'EBUSY: resource busy' });
    assert.ok(report.includes('EBUSY: resource busy'));
    assert.ok(report.includes('被占用'));
    assert.ok(report.includes('归档'));
    assert.ok(!report.includes('里还有'));
  });

  it('lists the files when files are still inside, as before', () => {
    const report = leftoverReport({ path, leftover: [join(path, 'a.txt')] });
    assert.ok(report.includes('里还有 1 项'));
    assert.ok(report.includes(join(path, 'a.txt')));
    assert.ok(!report.includes('系统给出的原因'));
  });
});

describe('command line', () => {
  /** @param {string} cwd @param {...string} args */
  function cli(cwd, ...args) {
    const result = spawnSync(process.execPath, [SCRIPT, ...args], { cwd, encoding: 'utf8' });
    return { code: result.status, stdout: result.stdout, stderr: result.stderr };
  }

  it('check exits 0 in the worktree and 1 in the primary checkout', () => {
    const { path } = startIssue();
    assert.strictEqual(cli(path, 'check', '7').code, 0);
    const inPrimary = cli(primary, 'check', '7');
    assert.strictEqual(inPrimary.code, 1);
    assert.ok(inPrimary.stderr.includes('不是 Issue #7 的工作树'));
  });

  it('prints a refusal as a message, not as a stack trace', () => {
    const result = cli(primary, 'done', '7');
    assert.strictEqual(result.code, 1);
    assert.strictEqual(result.stderr.trim(), `没有找到 Issue #7 的工作树：${join(root, 'repo-7')}`);
  });

  each([[[]], [['start', '7']], [['unknown', '7']]])('exits 2 with usage for %j', (args) => {
    const result = cli(primary, ...args);
    assert.strictEqual(result.code, 2);
    assert.match(result.stderr, /^Usage:/);
  });
});
