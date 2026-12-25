import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  realpathSync,
  renameSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { after, afterEach, before, beforeEach, describe, it as nodeIt, mock } from 'node:test';
import {
  DONE_MARKER,
  LOCK_PREFIX,
  RESIDUE_ITEMS,
  WORK_DIRS,
  WorkspaceError,
  behindReport,
  dryRun,
  emptyTrash,
  followUps,
  holdersOf,
  install,
  pendingDecision,
  startIssue as startWithChecks,
  startPreflight,
  toolingChanges,
  toolingReport,
  trashPath,
  branchName,
  issuesOfBranch,
  ownIssues,
  parseArgs,
  check,
  done,
  listWorktrees,
  primaryRoot,
  legacyWorktreePath,
  leftoverReport,
  removeLeftovers,
  residue,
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
// copied for each test.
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
  // Like the real repository's: worktrees, dependencies and scratch folders are ignored.
  writeFileSync(
    join(repo, '.gitignore'),
    '.claude/worktrees/\nnode_modules/\n.venv/\n.work/\n*.pyd\n',
  );
  git(repo, 'add', '.gitignore');
  commitFile(repo, 'README.md');
  git(repo, 'push', '--quiet', '-u', 'origin', 'main');
});
after(() => rmSync(template, { recursive: true, force: true }));

/**
 * Points a copied repository at the copied "origin" next to it. A relative URL would not do: Git
 * resolves it from the worktree it runs in, and worktrees are at different depths (#156).
 */
function useOwnOrigin() {
  const config = join(primary, '.git', 'config');
  const url = join(root, 'remote.git').replaceAll('\\', '/');
  writeFileSync(config, readFileSync(config, 'utf8').replace('../remote.git', url));
}

beforeEach(() => {
  // Git reports real paths, and the macOS temp folder sits behind a symlink (/var -> /private/var).
  root = realpathSync(mkdtempSync(join(tmpdir(), 'workspace-')));
  cpSync(template, root, { recursive: true });
  primary = join(root, 'repo');
  remote = join(root, 'remote.git');
  useOwnOrigin();
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

/** @param {string} issue */
const nested = (issue) => join(primary, '.claude', 'worktrees', issue);

const startIssue = (issue = '7', slug = 'example') =>
  start({ cwd: primary, issue, type: 'chore', slug });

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

  it('puts the worktree into .claude/worktrees of the primary checkout (#156)', () => {
    assert.strictEqual(worktreePath(primary, '41'), join(primary, '.claude', 'worktrees', '41'));
    assert.strictEqual(legacyWorktreePath(primary, '41'), join(root, 'repo-41'));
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
    assert.strictEqual(path, nested('7'));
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
    for (const place of [nested('7'), join(root, 'repo-7')]) {
      mkdirSync(place, { recursive: true });
      assert.throws(() => startIssue(), /目录已经存在/);
      assert.strictEqual(exists(primary, 'refs/heads/chore/7-example'), false);
      rmSync(place, { recursive: true });
    }
  });

  it('locks the worktree and keeps the primary checkout clean (#156 标准 3、6)', () => {
    const { path } = startIssue();
    const entry = listWorktrees(primary).find(({ branch }) => branch === 'chore/7-example');
    assert.ok(entry?.lock?.startsWith(LOCK_PREFIX));
    assert.strictEqual(git(primary, 'status', '--porcelain'), '');
    assert.throws(() => git(primary, 'worktree', 'remove', path), /locked/);
  });

  it('refuses when the primary checkout does not ignore the worktrees yet, or they are a link', () => {
    writeFileSync(join(primary, '.gitignore'), 'node_modules/\n');
    assert.throws(() => startIssue(), /还没有忽略 \.claude\/worktrees/);
    git(primary, 'checkout', '--quiet', '.gitignore');
    mkdirSync(join(root, 'elsewhere'));
    mkdirSync(join(primary, '.claude'));
    symlinkSync(join(root, 'elsewhere'), join(primary, '.claude', 'worktrees'), 'junction');
    assert.throws(() => startIssue(), /是链接/);
    assert.strictEqual(exists(primary, 'refs/heads/chore/7-example'), false);
    assert.deepStrictEqual(readdirSync(join(root, 'elsewhere')), []);
  });

  it('refuses when the issue already has a branch, and creates no directory', () => {
    git(primary, 'branch', 'fix/7-earlier-attempt');
    assert.throws(() => startIssue(), /已经有分支 fix\/7-earlier-attempt/);
    assert.strictEqual(existsSync(nested('7')), false);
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
    });
    assert.strictEqual(second.path, nested('8'));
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

describe('several issues in one worktree (#115)', () => {
  const share = () =>
    start({ cwd: primary, issue: '80', type: 'feat', slug: 'example', others: ['79', '81'] });
  const nothingCreated = (/** @type {string} */ issue) =>
    !existsSync(nested(issue)) && !git(primary, 'branch', '--list', `*/${issue}-*`);

  it('lists the issues in the branch setting, readable from every worktree, gone with the branch', () => {
    const { path, branch } = share();
    assert.deepStrictEqual(issuesOfBranch(path, branch), [80, 79, 81]);
    assert.deepStrictEqual(issuesOfBranch(primary, branch), [80, 79, 81]);
    git(primary, 'worktree', 'unlock', path);
    git(primary, 'worktree', 'remove', path);
    git(primary, 'branch', '--quiet', '-D', branch);
    assert.deepStrictEqual(issuesOfBranch(primary, branch), [80]);
    start({ cwd: primary, issue: '79', type: 'feat', slug: 'again' });
  });

  it('says how to finish when the list cannot be written', () => {
    writeFileSync(join(primary, '.git', 'config.lock'), '');
    assert.throws(
      share,
      /编号清单没有写入[\s\S]*git config branch\.feat\/80-example\.aglIssues "80 79 81"/,
    );
  });

  it('ignores closing references of other repositories', () => {
    const url = (/** @type {string} */ repo, /** @type {number} */ number) => ({
      number,
      url: `https://github.com/me/${repo}/issues/${number}`,
    });
    assert.deepStrictEqual(
      ownIssues('https://github.com/me/repo/pull/12', [url('repo', 80), url('repo-2', 900)]),
      [80],
    );
  });

  it('writes no setting for a single issue', () => {
    const { branch } = startIssue();
    assert.deepStrictEqual(issuesOfBranch(primary, branch), [7]);
    assert.ok(!git(primary, 'config', '--list').toLowerCase().includes('aglissues'));
  });

  it('refuses to start an issue that was merged into another worktree (标准 3)', () => {
    const { path } = share();
    for (const others of [[], ['90']]) {
      assert.throws(
        () => start({ cwd: primary, issue: '79', type: 'feat', slug: 'again', others }),
        (error) => error.message.includes(`已并入 Issue #80 的工作树 ${path}`),
      );
    }
    assert.throws(
      () => start({ cwd: primary, issue: '90', type: 'feat', slug: 'x', others: ['79'] }),
      /Issue #79 已并入 Issue #80/,
    );
    assert.ok(nothingCreated('79'));
    assert.ok(nothingCreated('90'));
  });

  it('does not take issue 7 for a merged issue 79', () => {
    share();
    assert.ok(existsSync(startIssue('7').path));
  });

  it('refuses when a merged issue has its own branch, or is listed twice', () => {
    startIssue('79');
    assert.throws(share, /目录已经存在/);
    assert.throws(
      () => start({ cwd: primary, issue: '80', type: 'feat', slug: 'x', others: ['80'] }),
      /编号重复/,
    );
    assert.ok(nothingCreated('80'));
  });

  it('check and done name the main issue when given a merged one (标准 4)', () => {
    const { path } = share();
    assert.match(check({ cwd: path, issue: '80' }).message, /^Issue #80、#79、#81：/);
    const merged = check({ cwd: path, issue: '79' });
    assert.strictEqual(merged.ok, false);
    assert.match(merged.message, /主编号是 80。请运行 check 80/);
    assert.throws(() => done({ cwd: primary, issue: '79', mergedPrs: () => [] }), /请运行 done 80/);
    assert.ok(existsSync(path));
  });

  it('dry run lists the pull request and branch issues, without refusing a mismatch (标准 4)', () => {
    const { path } = share();
    const tip = commitFile(path, 'feature.txt');
    const report = dryRun({
      cwd: primary,
      issue: '80',
      mergedPrs: () => [{ number: 12, headSha: tip }],
      github: {
        issue: (issue) => ({
          state: issue === '79' ? 'OPEN' : 'CLOSED',
          title: `Issue ${issue}`,
          milestone: issue === '82' ? 'v0.2' : null,
        }),
        milestoneOpen: () => 3,
        pr: () => ({ body: '', comments: [], closes: [80, 81, 82] }),
      },
      processes: () => [],
    });
    assert.strictEqual(report.ok, true);
    assert.deepStrictEqual(
      report.issues?.map(({ issue, state, linked, milestoneOpen }) => [
        issue,
        state,
        linked,
        milestoneOpen,
      ]),
      [
        [80, 'CLOSED', true, null],
        [79, 'OPEN', false, null],
        [81, 'CLOSED', true, null],
        [82, 'CLOSED', true, 3],
      ],
    );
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

  it('removes the empty directory of a worktree that is already gone (#119 标准 4)', () => {
    const path = nested('7');
    mkdirSync(join(path, '.venv', 'Lib'), { recursive: true });
    assert.throws(() => done({ cwd: path, issue: '7', mergedPrs: notMerged }));
    advanceRemoteMain();
    const result = done({ cwd: primary, issue: '7', mergedPrs: notMerged });
    assert.strictEqual(existsSync(path), false);
    assert.strictEqual(result.pr, null);
    assert.strictEqual(result.synced, true);
    assert.strictEqual(leftoverReport(result), null);
  });

  it('refuses a directory without worktree and branch that still holds a file (#119 标准 4)', () => {
    const path = nested('7');
    mkdirSync(join(path, 'sub'), { recursive: true });
    writeFileSync(join(path, 'sub', 'note.txt'), 'keep\n');
    assert.throws(
      () => done({ cwd: primary, issue: '7', mergedPrs: notMerged }),
      /只剩目录[\s\S]*请用户确认后手动删除/,
    );
    assert.ok(existsSync(join(path, 'sub', 'note.txt')));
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

  /** Does what a `git worktree remove` that fails half way does: Git unregisters, files stay. */
  const halfRemove = (/** @type {string} */ path) => {
    rmSync(join(path, '.git'));
    git(primary, 'worktree', 'prune');
  };

  it('finishes the job when git worktree remove gave up half way (#16 标准 10)', () => {
    const issue = pushedIssue();
    const removeWorktree = mock.fn((/** @type {string} */ _primary, /** @type {string} */ path) => {
      halfRemove(path);
      return { ok: false, stderr: 'error: failed to delete: Invalid argument' };
    });
    const result = done({
      cwd: primary,
      issue: '7',
      mergedPrs: merged(issue.tip),
      removeWorktree,
      delayMs: 0,
    });
    // The first run finished it, so there was no earlier one to go on from (#156).
    assert.strictEqual(result.resumed, false);
    assert.deepStrictEqual(result.residue, []);
    assert.strictEqual(removeWorktree.mock.callCount(), 1);
    assert.strictEqual(existsSync(issue.path), false);
    assert.strictEqual(exists(primary, `refs/heads/${issue.branch}`), false);
    assert.strictEqual(result.synced, true);
  });

  it('can be run again after it stopped half way, and still checks the commits (#16 标准 10)', () => {
    const issue = pushedIssue();
    git(primary, 'worktree', 'unlock', issue.path);
    halfRemove(issue.path);
    assert.ok(listWorktrees(primary).every((entry) => entry.path !== issue.path));
    // A commit the pull request never got: refused, nothing deleted.
    publishPullHead(issue.tip);
    const extra = commitFile(primary, 'unrelated.txt');
    git(primary, 'branch', '-f', issue.branch, extra);
    assert.throws(
      () => done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip) }),
      /合并之后还有新的提交/,
    );
    assert.ok(stillThere(issue));
    git(primary, 'branch', '-f', issue.branch, issue.tip);
    git(primary, 'reset', '--quiet', '--hard', 'origin/main');
    const result = done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip) });
    assert.strictEqual(result.resumed, true);
    assert.strictEqual(stillThere(issue), false);
    assert.strictEqual(existsSync(issue.path), false);
  });

  it('retries git worktree remove while the worktree is still registered (#16 标准 12)', () => {
    const issue = pushedIssue();
    let calls = 0;
    const removeWorktree = (/** @type {string} */ cwd, /** @type {string} */ path) => {
      calls += 1;
      if (calls === 1) return { ok: false, stderr: 'Permission denied' };
      return { ok: true, stderr: '' };
    };
    // The second call "succeeds" without deleting; remove the worktree for real so the rest runs.
    const real = (/** @type {string} */ cwd, /** @type {string} */ path) => {
      const result = removeWorktree(cwd, path);
      if (result.ok) git(primary, 'worktree', 'remove', path);
      return result;
    };
    const result = done({
      cwd: primary,
      issue: '7',
      mergedPrs: merged(issue.tip),
      removeWorktree: real,
      delayMs: 0,
    });
    assert.strictEqual(calls, 2);
    assert.strictEqual(result.resumed, false);
    assert.strictEqual(stillThere(issue), false);
  });

  it('gives up after the last attempt and keeps the branch when the worktree stays registered', () => {
    const issue = pushedIssue();
    const removeWorktree = mock.fn(() => ({ ok: false, stderr: 'Permission denied' }));
    assert.throws(
      () =>
        done({
          cwd: primary,
          issue: '7',
          mergedPrs: merged(issue.tip),
          removeWorktree,
          attempts: 3,
          delayMs: 0,
        }),
      /删除工作树失败，分支和工作树的登记都还在[\s\S]*重新运行 done/,
    );
    assert.strictEqual(removeWorktree.mock.callCount(), 3);
    assert.ok(stillThere(issue));
  });

  describe('the place of the worktree and a clean finish (#156)', () => {
    /** Puts files where npm ci and uv sync put theirs. @param {string} path */
    function installed(path) {
      for (const dir of ['.venv', 'node_modules']) {
        mkdirSync(join(path, dir, 'pkg'), { recursive: true });
        writeFileSync(join(path, dir, 'pkg', 'module.pyd'), 'binary\n');
      }
    }
    const lockOf = (/** @type {string} */ branch) =>
      listWorktrees(primary).find((entry) => entry.branch === branch)?.lock;
    const untouched = (/** @type {{ path: string, branch: string }} */ issue) =>
      stillThere(issue) &&
      ['.venv', 'node_modules'].every((dir) =>
        existsSync(join(issue.path, dir, 'pkg', 'module.pyd')),
      ) &&
      lockOf(issue.branch)?.startsWith(LOCK_PREFIX) === true;
    /** @param {{ tip: string }} issue @param {object} [options] */
    const finish = (issue, options = {}) =>
      done({ cwd: primary, issue: '7', mergedPrs: merged(issue.tip), delayMs: 0, ...options });
    const clean = (/** @type {{ path: string, branch: string }} */ issue) => {
      assert.strictEqual(existsSync(issue.path), false);
      assert.strictEqual(exists(primary, `refs/heads/${issue.branch}`), false);
      assert.strictEqual(listWorktrees(primary).length, 1);
      const admin = join(primary, '.git', 'worktrees');
      assert.deepStrictEqual(existsSync(admin) ? readdirSync(admin) : [], []);
      assert.ok(!git(primary, 'config', '--list').includes(`branch.${issue.branch}.`));
    };

    it('finishes at once and leaves nothing (标准 4、10)', () => {
      const issue = pushedIssue();
      installed(issue.path);
      const result = finish(issue);
      assert.strictEqual(result.resumed, false);
      assert.deepStrictEqual(result.residue, []);
      clean(issue);
    });

    it('still checks and finishes a worktree next to the primary checkout (标准 4)', () => {
      const path = join(root, 'repo-7');
      const branch = 'chore/7-example';
      git(primary, 'worktree', 'add', '--quiet', '--no-track', '-b', branch, path, 'origin/main');
      const tip = commitFile(path, 'feature.txt');
      installed(path);
      assert.strictEqual(check({ cwd: path, issue: '7' }).ok, true);
      assert.throws(() => startIssue(), /目录已经存在/);
      const result = finish({ tip });
      assert.strictEqual(result.path, path);
      assert.deepStrictEqual(result.residue, []);
      clean({ path, branch });
    });

    it('deletes and unlocks nothing when a check fails (标准 4、12)', () => {
      const issue = pushedIssue();
      installed(issue.path);
      publishPullHead(issue.tip);
      assert.throws(() => finish(issue, { mergedPrs: notMerged }), /还没有已合并的 PR/);
      assert.ok(untouched(issue));
      writeFileSync(join(issue.path, 'draft.txt'), 'x\n');
      assert.throws(() => finish(issue), /1 个未提交的改动/);
      assert.ok(untouched(issue));
      commitFile(issue.path, 'draft.txt');
      assert.throws(() => finish(issue), /合并之后还有新的提交/);
      assert.ok(untouched(issue));
    });

    it('leaves a lock alone that start did not make', () => {
      const issue = pushedIssue();
      git(primary, 'worktree', 'unlock', issue.path);
      git(primary, 'worktree', 'lock', '--reason', 'keep for the demo', issue.path);
      assert.throws(() => finish(issue), /不是 start 加的锁（原因：keep for the demo）/);
      assert.strictEqual(lockOf(issue.branch), 'keep for the demo');
      assert.ok(stillThere(issue));
    });

    it('refuses a worktree without its .git file instead of asking the checkout around it', () => {
      const issue = pushedIssue();
      writeFileSync(join(issue.path, 'draft.txt'), 'not committed\n');
      rmSync(join(issue.path, '.git'));
      assert.throws(() => finish(issue), /\.git 文件不在了/);
      assert.ok(existsSync(join(issue.path, 'draft.txt')));
    });

    it('refuses a worktree directory that became a link, and touches no target', () => {
      const issue = pushedIssue();
      const elsewhere = join(root, 'elsewhere');
      renameSync(issue.path, elsewhere);
      symlinkSync(elsewhere, issue.path, 'junction');
      assert.throws(() => finish(issue), /是链接/);
      assert.ok(existsSync(join(elsewhere, 'feature.txt')));
    });

    it('removes a dependency folder that is a link without touching its target', () => {
      const issue = pushedIssue();
      const shared = join(root, 'shared-venv');
      mkdirSync(shared);
      writeFileSync(join(shared, 'keep.txt'), 'keep\n');
      symlinkSync(shared, join(issue.path, '.venv'), 'junction');
      // Git's `.venv/` pattern matches only real directories, so the link must be ignored by name.
      writeFileSync(join(primary, '.git', 'info', 'exclude'), '.venv\n');
      assert.deepStrictEqual(finish(issue).residue, []);
      clean(issue);
      assert.ok(existsSync(join(shared, 'keep.txt')));
    });

    // Criterion 11: each stop is followed by a normal run, which has to finish the job.
    const boom = () => {
      throw new Error('simulated: the process was killed');
    };
    /** @type {[string, () => object][]} */
    const stops = [
      ['after unlocking', () => ({ remove: boom })],
      ['after deleting the dependencies', () => ({ removeWorktree: boom })],
      [
        'after git worktree remove',
        () => ({
          removeWorktree: (/** @type {string} */ cwd, /** @type {string} */ path) => {
            git(cwd, 'worktree', 'remove', path);
            return boom();
          },
        }),
      ],
      [
        'while Git was deleting files',
        () => ({
          removeWorktree: (/** @type {string} */ _cwd, /** @type {string} */ path) => {
            rmSync(join(path, 'feature.txt'));
            return boom();
          },
        }),
      ],
      [
        'while Git was deleting files, .git first',
        () => ({
          removeWorktree: (/** @type {string} */ _cwd, /** @type {string} */ path) => {
            rmSync(join(path, '.git'));
            return boom();
          },
        }),
      ],
      [
        'when Git gave up and a file was held',
        () => ({
          removeWorktree: (/** @type {string} */ _cwd, /** @type {string} */ path) => {
            halfRemove(path);
            return { ok: false, stderr: 'Invalid argument' };
          },
          remove: (/** @type {string} */ path, /** @type {object} */ options) => {
            if (existsSync(join(path, 'feature.txt')) || path.endsWith('feature.txt')) boom();
            rmSync(path, options);
          },
        }),
      ],
    ];
    for (const [when, options] of stops) {
      it(`goes on after a stop ${when} (标准 11)`, () => {
        const issue = pushedIssue();
        installed(issue.path);
        assert.throws(() => finish(issue, options()));
        assert.ok(exists(primary, `refs/heads/${issue.branch}`));
        const result = finish(issue);
        assert.strictEqual(result.resumed, true);
        assert.deepStrictEqual(result.residue, []);
        clean(issue);
      });
    }

    it('does not take new work for the traces of a stopped run', () => {
      const issue = pushedIssue();
      assert.throws(() => finish(issue, { removeWorktree: boom }));
      rmSync(join(issue.path, 'README.md'));
      writeFileSync(join(issue.path, 'new.txt'), 'new work\n');
      assert.throws(() => finish(issue), /2 个未提交的改动/);
      assert.ok(existsSync(join(issue.path, 'new.txt')));
      // Also without the .git file: the answer must not come from the checkout around it.
      rmSync(join(issue.path, '.git'));
      assert.throws(() => finish(issue), /2 个未提交的改动/);
      assert.ok(existsSync(join(issue.path, 'new.txt')));
    });

    it('finds the registration when Git writes relative paths', () => {
      git(primary, 'config', 'worktree.useRelativePaths', 'true');
      const { path } = startIssue();
      const left = residue(primary, { path, branch: null, admin: undefined });
      assert.ok(left.some((item) => item.startsWith('登记')));
    });

    it('reports the finished cleanup when origin cannot be reached', () => {
      const issue = pushedIssue();
      git(primary, 'remote', 'set-url', 'origin', join(root, 'unreachable.git'));
      const result = finish(issue);
      assert.strictEqual(result.synced, false);
      assert.deepStrictEqual(result.residue, []);
      clean(issue);
    });

    it('names everything that is left, whatever the commands reported (标准 10)', () => {
      const { path, branch } = startIssue();
      const admin = join(primary, '.git', 'worktrees', '7');
      mkdirSync(trashPath(primary));
      writeFileSync(join(trashPath(primary), 'held.pyd'), 'x\n');
      const left = residue(primary, { path, branch, admin });
      assert.strictEqual(left.length, RESIDUE_ITEMS.length);
      for (const [index, start] of [
        `目录 ${path}`,
        `本地分支 ${branch}`,
        'git worktree list 里还有',
        `登记（和锁）${admin}`,
        '回收目录',
      ].entries()) {
        assert.ok(left[index]?.startsWith(start), left[index]);
      }
      // Found by the path it points at, without knowing its name.
      assert.strictEqual(residue(primary, { path, branch, admin: undefined }).length, 5);
    });
  });

  it('dry run reports everything and changes nothing (#16 标准 1)', () => {
    const issue = pushedIssue();
    writeFileSync(join(issue.path, 'draft.txt'), 'not committed\n');
    const body = [
      '## 风险与后续',
      '### 未验证',
      '无（x）',
      '### 决定记录',
      '| 事项 | 推荐和理由 | 决定 | 跟进 |',
      '### 后续',
      '- [Claude] 合并后 main 上的 CI 通过',
      '- [用户] 在网页上确认表单',
      '- [另开 Issue] 截屏偶尔黑帧 #120',
      '- 没有标记的一条',
    ].join('\n');
    const report = dryRun({
      cwd: primary,
      issue: '7',
      mergedPrs: merged(issue.tip),
      github: {
        issue: () => ({ state: 'CLOSED', title: 'Example', milestone: 'v0.2' }),
        milestoneOpen: () => 3,
        pr: () => ({ body, comments: ['hi', `${DONE_MARKER}\n- [x] CI 通过`] }),
      },
      processes: () => [
        {
          pid: 1,
          name: 'python.exe',
          executable: join(issue.path, '.venv', 'python'),
          commandLine: null,
        },
        { pid: 2, name: 'other', executable: '/usr/bin/other', commandLine: 'other' },
      ],
    });
    assert.strictEqual(report.ok, false);
    assert.strictEqual(report.uncommitted, 1);
    assert.deepStrictEqual(report.problems, [
      `工作树里还有 1 个未提交的改动，没有删除：${issue.path}`,
    ]);
    assert.strictEqual(report.pr, 12);
    assert.strictEqual(report.commitsInPr, true);
    assert.strictEqual(report.branch, issue.branch);
    assert.strictEqual(report.issueState, 'CLOSED');
    assert.strictEqual(report.milestoneOpen, 3);
    assert.deepStrictEqual(report.followUps?.claude, ['合并后 main 上的 CI 通过']);
    assert.deepStrictEqual(report.followUps?.user, ['在网页上确认表单']);
    assert.deepStrictEqual(report.followUps?.issue, ['截屏偶尔黑帧 #120']);
    assert.deepStrictEqual(report.followUps?.untagged, ['没有标记的一条']);
    assert.match(report.followUps?.decisions ?? '', /事项/);
    assert.match(report.doneComment ?? '', /CI 通过/);
    assert.deepStrictEqual(
      report.holders.map((holder) => holder.pid),
      [1],
    );
    assert.ok(stillThere(issue));
    assert.ok(existsSync(join(issue.path, 'draft.txt')));
  });

  it('dry run passes when the worktree is ready to go', () => {
    const issue = pushedIssue();
    const report = dryRun({
      cwd: primary,
      issue: '7',
      mergedPrs: merged(issue.tip),
      github: {
        issue: () => ({ state: 'CLOSED', title: 'Example', milestone: null }),
        milestoneOpen: () => null,
        pr: () => ({ body: '', comments: [] }),
      },
      processes: () => [],
    });
    assert.strictEqual(report.ok, true);
    assert.strictEqual(report.milestoneOpen, null);
    assert.strictEqual(report.doneComment, null);
    assert.ok(stillThere(issue));
  });

  it('reports the tooling files a fast-forward brought in (#16 标准 5)', () => {
    const before = git(primary, 'rev-parse', 'HEAD');
    mkdirSync(join(primary, 'scripts'));
    commitFile(primary, 'scripts/new.mjs');
    mkdirSync(join(primary, 'docs'));
    const after = commitFile(primary, 'docs/note.md');
    assert.deepStrictEqual(toolingChanges(primary, before, after), ['scripts/new.mjs']);
    assert.deepStrictEqual(toolingChanges(primary, after, after), []);
    assert.match(toolingReport(['scripts/new.mjs']) ?? '', /建议新开一个调度会话/);
    assert.strictEqual(toolingReport([]), null);
  });
});

describe('recycle folder (#16 标准 11)', () => {
  /**
   * Makes `remove` fail for files "held by another process", as Windows does for a loaded .pyd.
   * A held file that was moved away is free again, like on Windows.
   * @param {string[]} held
   */
  function holding(held) {
    return (/** @type {string} */ path, /** @type {{ recursive: boolean }} */ options) => {
      const blocked = held.find(
        (file) =>
          existsSync(file) &&
          (file === path || file.startsWith(`${path}/`) || file.startsWith(`${path}\\`)),
      );
      if (blocked) throw new Error(`EPERM: operation not permitted, unlink '${blocked}'`);
      rmSync(path, options);
    };
  }

  it('moves held ignored files out of the way and removes the directory', () => {
    const dir = join(root, 'repo-7');
    const pyd = join(dir, '.venv', 'Lib', 'site-packages', '_core.pyd');
    mkdirSync(dirname(pyd), { recursive: true });
    writeFileSync(pyd, 'binary\n');
    writeFileSync(join(dir, 'README.md'), 'committed\n');
    const trash = trashPath(primary);
    const result = removeLeftovers(dir, holding([pyd]), { all: true, trash });
    assert.deepStrictEqual(result, { files: [], trashed: [pyd] });
    assert.strictEqual(existsSync(dir), false);
    assert.strictEqual(readdirSync(trash).length, 1);
  });

  it('does not move a held file outside .venv and node_modules, and reports it', () => {
    const dir = join(root, 'repo-7');
    const tracked = join(dir, 'src', 'module.py');
    mkdirSync(dirname(tracked), { recursive: true });
    writeFileSync(tracked, 'code\n');
    const result = removeLeftovers(dir, holding([tracked]), {
      all: true,
      trash: trashPath(primary),
    });
    assert.deepStrictEqual(result.files, [tracked]);
    assert.deepStrictEqual(result.trashed, []);
    assert.match(result.error ?? '', /没有移走/);
    assert.ok(existsSync(tracked));
    assert.strictEqual(existsSync(trashPath(primary)), false);
  });

  it('empties the files no one holds any more on the next run, and keeps the held ones', () => {
    const trash = trashPath(primary);
    mkdirSync(trash);
    writeFileSync(join(trash, 'free.pyd'), 'x\n');
    writeFileSync(join(trash, 'held.pyd'), 'x\n');
    const result = emptyTrash(primary, holding([join(trash, 'held.pyd')]));
    assert.deepStrictEqual(result, { removed: 1, kept: 1 });
    assert.deepStrictEqual(readdirSync(trash), ['held.pyd']);
    assert.deepStrictEqual(emptyTrash(primary), { removed: 1, kept: 0 });
    assert.strictEqual(existsSync(trash), false);
  });

  it('sits next to the primary checkout, outside every checkout', () => {
    assert.strictEqual(trashPath(primary), join(root, '.agl-trash'));
  });
});

describe('holdersOf', () => {
  const path = join(tmpdir(), 'repo-16');
  /** @param {number} pid @param {string | null} executable @param {string | null} commandLine */
  const proc = (pid, executable, commandLine = null) => ({
    pid,
    name: 'x',
    executable,
    commandLine,
  });

  it('finds programs and command lines inside the worktree, not in a sibling with a longer number', () => {
    const found = holdersOf(
      path,
      [
        proc(1, join(path, '.venv', 'Scripts', 'python.exe')),
        proc(2, 'node', `node "${join(path, 'scripts', 'x.mjs')}"`),
        proc(3, join(`${path}0`, 'python.exe')),
        proc(4, 'pwsh', `pwsh -c cd ${path}`),
        proc(5, null, null),
      ],
      999,
    );
    assert.deepStrictEqual(
      found.map((entry) => entry.pid),
      [1, 2, 4],
    );
  });

  it('never lists the shells that started the check, even when their command line names the worktree', () => {
    const found = holdersOf(
      path,
      [
        { pid: 1, parent: 0, name: 'bash', executable: null, commandLine: `bash -c "cd ${path}"` },
        { pid: 7, parent: 1, name: 'node', executable: null, commandLine: 'node workspace.mjs' },
        { pid: 9, parent: 0, name: 'python', executable: join(path, 'python'), commandLine: null },
      ],
      7,
    );
    assert.deepStrictEqual(
      found.map((entry) => entry.pid),
      [9],
    );
  });

  it('never lists the running process itself', () => {
    assert.deepStrictEqual(holdersOf(path, [proc(7, join(path, 'node'))], 7), []);
  });
});

describe('followUps', () => {
  it('reads the whole risks section of an old PR without ### 后续', () => {
    const result = followUps('## 风险与后续\n- 合并后确认 CI\n');
    assert.deepStrictEqual(result.untagged, ['合并后确认 CI']);
    assert.strictEqual(result.decisions, null);
  });
});

describe('start with checks (#82)', () => {
  /** @param {Partial<ReturnType<import('./workspace.mjs').StartGitHub['issue']>>} [issue] */
  function fakeGitHub(issue = {}, login = 'me') {
    return {
      login: () => login,
      issue: () => ({
        title: '【维护】流程：例子',
        state: 'OPEN',
        body: '### 决定\n\n用户 2026-12-23 决定：选 A。\n\n### 验收标准\n\n- [ ] 1. 待决定的事都写清楚',
        labels: ['type:chore'],
        milestone: null,
        ...issue,
      }),
      milestones: () => [
        { title: 'v0.2 规则 agent 自主采集', number: 3, open: 7 },
        { title: 'v0.1 Claude 在环采集', number: 2, open: 0 },
      ],
      assign: mock.fn(),
    };
  }
  const ok = () => Promise.resolve({ code: 0, output: 'done\n' });

  it('refuses a different GitHub account and changes nothing (标准 3)', async () => {
    const github = fakeGitHub({}, 'someone-else');
    await assert.rejects(
      startWithChecks({
        cwd: primary,
        issue: '7',
        type: 'chore',
        slug: 'x',
        github,
        expectedUser: 'me',
        run: ok,
      }),
      /GitHub 账号不一致：当前是 someone-else，CLAUDE_GH_USER 是 me。没有改动任何东西/,
    );
    assert.strictEqual(existsSync(nested('7')), false);
    assert.strictEqual(exists(primary, 'refs/heads/chore/7-x'), false);
    assert.strictEqual(github.assign.mock.callCount(), 0);
  });

  it('refuses when CLAUDE_GH_USER is not set', () => {
    assert.throws(
      () => startPreflight({ issue: '7', github: fakeGitHub(), expectedUser: undefined }),
      /没有设置环境变量 CLAUDE_GH_USER/,
    );
  });

  each([
    [{ state: 'CLOSED' }, /已关闭/],
    [{ labels: ['status:needs-decision'] }, /status:needs-decision/],
    [{ labels: ['status:blocked'] }, /status:blocked/],
  ])('refuses %j', (issue, message) => {
    assert.throws(
      () => startPreflight({ issue: '7', github: fakeGitHub(issue), expectedUser: 'me' }),
      message,
    );
  });

  it('stops on “待决定” without a label until the user confirms (标准 5)', () => {
    const github = fakeGitHub({ body: '### 决定\n\n待决定\n\n### 验收标准\n\n- [ ] 1. x' });
    assert.throws(
      () => startPreflight({ issue: '7', github, expectedUser: 'me' }),
      /“决定”里还有“待决定”[\s\S]*--allow-pending/,
    );
    assert.doesNotThrow(() =>
      startPreflight({ issue: '7', github, expectedUser: 'me', allowPending: true }),
    );
  });

  it('reads “待决定” only from the 决定 field', () => {
    assert.strictEqual(pendingDecision('### 决定\n\n选 A\n\n### 验收标准\n\n待决定的事'), false);
    assert.strictEqual(pendingDecision('### 决定\r\n\r\n待决定'), true);
    assert.strictEqual(pendingDecision('### 背景\n\n待决定'), false);
  });

  it('stops for a milestone that is not the earliest open one until the user confirms', () => {
    const github = fakeGitHub({ milestone: 'v0.3 以后' });
    assert.throws(
      () => startPreflight({ issue: '7', github, expectedUser: 'me' }),
      /当前最早的未完成里程碑是“v0.2 规则 agent 自主采集”[\s\S]*--allow-milestone/,
    );
    const confirmed = startPreflight({
      issue: '7',
      github,
      expectedUser: 'me',
      allowMilestone: true,
    });
    assert.strictEqual(confirmed.milestone, 'v0.3 以后');
    const current = startPreflight({
      issue: '7',
      github: fakeGitHub({ milestone: 'v0.2 规则 agent 自主采集' }),
      expectedUser: 'me',
    });
    assert.deepStrictEqual(current.notes, ['里程碑：v0.2 规则 agent 自主采集']);
  });

  it('notes a process issue without a milestone', () => {
    const result = startPreflight({ issue: '7', github: fakeGitHub(), expectedUser: 'me' });
    assert.match(result.notes[0] ?? '', /里程碑：无/);
  });

  it('creates the worktree, installs, assigns and times every step (标准 1)', async () => {
    const github = fakeGitHub();
    writeFileSync(join(primary, 'pyproject.toml'), '[project]\n');
    git(primary, 'add', 'pyproject.toml');
    git(primary, 'commit', '--quiet', '-m', 'python');
    git(primary, 'push', '--quiet', 'origin', 'main');
    const result = await startWithChecks({
      cwd: primary,
      issue: '7',
      type: 'chore',
      slug: 'x',
      github,
      expectedUser: 'me',
      run: ok,
    });
    assert.strictEqual(result.path, nested('7'));
    assert.strictEqual(github.assign.mock.callCount(), 1);
    assert.deepStrictEqual(
      result.timings.map((timing) => timing.step),
      ['git fetch', 'git worktree add', 'npm ci', 'uv sync', 'gh issue edit --add-assignee'],
    );
    assert.ok(result.timings.every((timing) => Number.isInteger(timing.ms) && timing.ms >= 0));
    assert.ok(result.totalMs >= 0);
  });

  it('checks every issue first, shows all refusals and changes nothing (#115 标准 2)', async () => {
    const github = fakeGitHub();
    const open = github.issue();
    github.issue = (/** @type {string} */ issue) => ({
      ...open,
      ...(issue === '79' ? { state: 'CLOSED' } : {}),
      ...(issue === '81' ? { labels: ['status:blocked'] } : {}),
    });
    const options = { cwd: primary, issue: '80', type: 'feat', slug: 'x', github, run: ok };
    await assert.rejects(
      startWithChecks({ ...options, expectedUser: 'me', others: ['79', '81'] }),
      /#79 已关闭[\s\S]*#81 带有 status:blocked/,
    );
    assert.strictEqual(existsSync(nested('80')), false);
    assert.strictEqual(exists(primary, 'refs/heads/feat/80-x'), false);
    assert.strictEqual(github.assign.mock.callCount(), 0);
  });

  it('assigns every issue and lists them for the branch (#115 标准 2)', async () => {
    const github = fakeGitHub();
    const result = await startWithChecks({
      cwd: primary,
      issue: '80',
      type: 'feat',
      slug: 'x',
      others: ['79'],
      github,
      expectedUser: 'me',
      run: ok,
    });
    assert.deepStrictEqual(
      github.assign.mock.calls.map((call) => call.arguments[0]),
      ['80', '79'],
    );
    assert.deepStrictEqual(issuesOfBranch(primary, result.branch), [80, 79]);
  });
});

describe('install (#82 标准 2)', () => {
  /** @param {string} dir */
  function project(dir) {
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'pyproject.toml'), '[project]\n');
    return dir;
  }

  it('runs npm ci and uv sync side by side', async () => {
    const dir = project(join(root, 'wt'));
    /** @type {string[]} */
    const started = [];
    /** @type {(() => void)[]} */
    const finish = [];
    const run = (/** @type {string} */ command) =>
      new Promise((resolveRun) => {
        started.push(command);
        finish.push(() => resolveRun({ code: 0, output: '' }));
      });
    const pending = install(dir, run);
    // Both started before either finished.
    assert.deepStrictEqual(started, ['npm ci', 'uv sync']);
    for (const release of finish) release();
    assert.deepStrictEqual(
      (await pending).map((timing) => timing.step),
      ['npm ci', 'uv sync'],
    );
  });

  it('runs only npm ci without a Python project', async () => {
    const dir = join(root, 'wt');
    mkdirSync(dir);
    const run = mock.fn(() => Promise.resolve({ code: 0, output: '' }));
    await install(dir, run);
    assert.deepStrictEqual(
      run.mock.calls.map((call) => call.arguments[0]),
      ['npm ci'],
    );
  });

  it('names the command that failed, where to rerun it, and shows only its output', async () => {
    const dir = project(join(root, 'wt'));
    const run = (/** @type {string} */ command) =>
      Promise.resolve(
        command === 'uv sync'
          ? { code: 2, output: 'error: lock file is out of date\n' }
          : { code: 0, output: 'npm noise\n' },
      );
    await assert.rejects(install(dir, run), (error) => {
      assert.ok(error instanceof WorkspaceError);
      assert.match(
        error.message,
        new RegExp(`uv sync 失败（退出码 2）。请在 .*wt 里重新运行 uv sync`),
      );
      assert.match(error.message, /lock file is out of date/);
      assert.doesNotMatch(error.message, /npm/);
      return true;
    });
  });

  it('reports both when both fail', async () => {
    const dir = project(join(root, 'wt'));
    const run = () => Promise.resolve({ code: 1, output: 'boom\n' });
    await assert.rejects(install(dir, run), /npm ci 失败[\s\S]*uv sync 失败/);
  });
});

describe('removeLeftovers', () => {
  it('removes a directory that holds only empty directories', () => {
    const dir = join(root, 'shell');
    mkdirSync(join(dir, 'node_modules', '@demo'), { recursive: true });
    assert.deepStrictEqual(removeLeftovers(dir), { files: [], trashed: [] });
    assert.strictEqual(existsSync(dir), false);
  });

  it('keeps a directory that still holds a file, and lists the file', () => {
    const dir = join(root, 'shell');
    mkdirSync(join(dir, 'node_modules'), { recursive: true });
    writeFileSync(join(dir, 'node_modules', 'locked.dll'), 'still here\n');
    assert.deepStrictEqual(removeLeftovers(dir), {
      files: [join(dir, 'node_modules', 'locked.dll')],
      trashed: [],
    });
    assert.strictEqual(existsSync(join(dir, 'node_modules', 'locked.dll')), true);
  });

  it('does nothing when the directory is already gone', () => {
    assert.deepStrictEqual(removeLeftovers(join(root, 'never-existed')), {
      files: [],
      trashed: [],
    });
  });

  it('reports the real reason when the directory cannot be removed', () => {
    const dir = join(root, 'shell');
    mkdirSync(dir);
    const busy = () => {
      throw new Error("EBUSY: resource busy or locked, rmdir 'shell'");
    };
    assert.deepStrictEqual(removeLeftovers(dir, busy), {
      files: [],
      trashed: [],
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
    assert.strictEqual(
      result.stderr.trim(),
      `Issue #7：没有找到 Issue #7 的工作树：${nested('7')}`,
    );
  });

  it('refuses --since without a commit before deleting anything (#16 标准 5)', () => {
    const { path } = startIssue();
    const empty = cli(primary, 'done', '7', '--since');
    assert.strictEqual(empty.code, 1);
    assert.match(empty.stderr, /--since 后面要写提交号/);
    const wrong = cli(primary, 'done', '7', '--since', 'not-a-commit');
    assert.strictEqual(wrong.code, 1);
    assert.match(wrong.stderr, /不是这个仓库里的提交：not-a-commit/);
    assert.ok(existsSync(path));
  });

  // PowerShell passes an unquoted `79,81` as two arguments.
  each([
    [['--with', '79,81']],
    [['--with', '79', '81']],
    [['--with=79,81', '--allow-milestone']],
    [['--allow-milestone', '--with', '79', '--with', '81']],
  ])('reads the merged issues from %j (#115)', (args) => {
    const parsed = parseArgs(['80', 'feat', 'x', ...args]);
    assert.deepStrictEqual(parsed.positional, ['80', 'feat', 'x']);
    assert.deepStrictEqual(parsed.others, ['79', '81']);
  });

  it('refuses --with without a number (#115)', () => {
    for (const flag of ['--with', '--with=']) {
      const result = cli(primary, 'start', '80', 'feat', 'x', flag);
      assert.strictEqual(result.code, 1);
      assert.match(result.stderr, /--with 后面要写 Issue 编号/);
    }
  });

  each([[[]], [['start', '7']], [['unknown', '7']]])('exits 2 with usage for %j', (args) => {
    const result = cli(primary, ...args);
    assert.strictEqual(result.code, 2);
    assert.match(result.stderr, /^Usage:/);
  });
});
