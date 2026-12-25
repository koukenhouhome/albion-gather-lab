import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import {
  cpSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  realpathSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { after, afterEach, before, beforeEach, describe, it as nodeIt } from 'node:test';
import {
  LIMITS,
  UNKNOWN_RETRIES,
  acceptanceBoxes,
  ciSummary,
  collectStatus,
  dependencyLines,
  format,
  gameCriteria,
  mentionedFiles,
  mentionedNumbers,
  statusGithubCli,
} from './repo-status.mjs';
import { ISSUES_KEY, start } from './workspace.mjs';

// Starting Git is slow on Windows, as in workspace.test.mjs.
const it = (/** @type {string} */ name, /** @type {() => void} */ fn) =>
  nodeIt(name, { timeout: 30_000 }, fn);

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
 * @param {string} name
 * @param {string} [content]
 */
function commitFile(cwd, name, content = `${name}\n`) {
  mkdirSync(dirname(join(cwd, name)), { recursive: true });
  writeFileSync(join(cwd, name), content);
  git(cwd, 'add', name);
  git(cwd, 'commit', '--quiet', '-m', `change ${name}`);
  return git(cwd, 'rev-parse', 'HEAD');
}

/** @type {string} */
let template;
/** @type {string} */
let root;
/** @type {string} */
let primary;

before(() => {
  template = mkdtempSync(join(tmpdir(), 'repo-status-template-'));
  const repo = join(template, 'repo');
  git(template, 'init', '--quiet', '--bare', '-b', 'main', 'remote.git');
  git(template, 'init', '--quiet', '-b', 'main', 'repo');
  git(repo, 'config', 'user.name', 'Test');
  git(repo, 'config', 'user.email', 'test@example.com');
  git(repo, 'config', 'commit.gpgsign', 'false');
  git(repo, 'remote', 'add', 'origin', '../remote.git');
  commitFile(repo, '.gitignore', '.claude/worktrees/\n');
  commitFile(repo, 'src/live.py', 'one\n');
  commitFile(repo, 'src/other.py');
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
  root = realpathSync(mkdtempSync(join(tmpdir(), 'repo-status-test-')));
  cpSync(template, root, { recursive: true });
  primary = join(root, 'repo');
  useOwnOrigin();
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

const URL = 'https://github.com/owner/repo';

const issue = (number, fields = {}) => ({
  number,
  title: `【功能】io：第 ${number} 个`,
  body: '',
  updatedAt: '2026-12-24T01:00:00Z',
  labels: [],
  milestone: null,
  assignees: [],
  comments: [],
  ...fields,
});

const pr = (number, branch, head, fields = {}) => ({
  number,
  title: `feat: change ${number}`,
  url: `${URL}/pull/${number}`,
  headRefName: branch,
  headRefOid: head,
  baseRefName: 'main',
  isDraft: false,
  mergeable: 'MERGEABLE',
  mergeStateStatus: 'CLEAN',
  updatedAt: '2026-12-24T01:00:00Z',
  body: '',
  statusCheckRollup: [],
  comments: [],
  closingIssuesReferences: [],
  ...fields,
});

/** A GitHub with nothing in it, except what a test puts there. */
const fakeGithub = (overrides = {}) => ({
  openPrs: () => [],
  mergeState: () => {
    throw new Error('mergeState was not expected');
  },
  mergedPrs: () => [],
  issues: () => [],
  milestones: () => [],
  states: () => new Map(),
  ...overrides,
});

const collect = (overrides = {}, options = {}) =>
  collectStatus({
    cwd: primary,
    github: fakeGithub(overrides),
    sleep: () => {},
    now: new Date('2026-12-24T06:00:00Z'),
    ...options,
  });

const startIssue = (number, slug = 'example') =>
  start({ cwd: primary, issue: String(number), type: 'feat', slug });

/** Pushes a commit to origin/main from another clone. */
function advanceMain(name, content) {
  const other = join(root, 'other');
  git(root, 'clone', '--quiet', join(root, 'remote.git'), other);
  git(other, 'config', 'user.name', 'Test');
  git(other, 'config', 'user.email', 'test@example.com');
  git(other, 'config', 'commit.gpgsign', 'false');
  commitFile(other, name, content);
  git(other, 'push', '--quiet', 'origin', 'main');
}

const fail = (message) => () => {
  throw new Error(message);
};

describe('collectStatus', () => {
  it('reports an empty repository without anything missing', () => {
    const report = collect();
    assert.deepStrictEqual(report.notFound, []);
    assert.deepStrictEqual(report.pullRequests, []);
    assert.deepStrictEqual(report.worktrees, []);
    assert.deepStrictEqual(report.issues, []);
    assert.match(report.checkedAt, /^2026-12-2[345] \d\d:\d\d:\d\d \S+/);
  });

  it('describes the primary checkout: branch, changes and how far it is behind', () => {
    advanceMain('new.txt', 'new\n');
    writeFileSync(join(primary, 'note.txt'), 'x');
    assert.deepStrictEqual(collect().mainCheckout, {
      path: primary,
      branch: 'main',
      uncommitted: 1,
      behind: 1,
    });
  });

  it('names the conflicting files of a pull request', () => {
    const { path, branch } = startIssue(7);
    const head = commitFile(path, 'src/live.py', 'branch\n');
    commitFile(path, 'src/fine.py');
    git(path, 'push', '--quiet', 'origin', branch);
    advanceMain('src/live.py', 'main\n');
    const report = collect({
      openPrs: () => [
        pr(20, branch, head, {
          mergeable: 'CONFLICTING',
          mergeStateStatus: 'DIRTY',
          closingIssuesReferences: [
            { number: 7, url: `${URL}/issues/7` },
            { number: 8, url: 'https://github.com/owner/another/issues/8' },
          ],
          comments: [{ createdAt: '2026-12-24T03:00:00Z' }, { createdAt: '2026-12-23T03:00:00Z' }],
        }),
      ],
    });
    assert.deepStrictEqual(report.notFound, []);
    assert.deepStrictEqual(report.pullRequests?.[0]?.conflicts, ['src/live.py']);
    assert.deepStrictEqual(report.pullRequests?.[0]?.closes, [7]);
    assert.strictEqual(
      report.pullRequests?.[0]?.lastComment,
      new Date('2026-12-24T03:00:00Z').toLocaleString('sv-SE'),
    );
    assert.strictEqual(report.worktrees?.[0]?.pr, 20);
  });

  it('asks again while GitHub is still computing the merge state', () => {
    let asked = 0;
    const waits = [];
    const report = collect(
      {
        openPrs: () => [
          pr(20, 'feat/7-x', 'abc', { mergeable: 'UNKNOWN', mergeStateStatus: 'UNKNOWN' }),
        ],
        mergeState: () => {
          asked += 1;
          return asked < 2
            ? { mergeable: 'UNKNOWN', mergeStateStatus: 'UNKNOWN' }
            : { mergeable: 'MERGEABLE', mergeStateStatus: 'BEHIND' };
        },
      },
      { sleep: (ms) => waits.push(ms) },
    );
    assert.strictEqual(waits.length, 2);
    assert.strictEqual(report.pullRequests?.[0]?.mergeState, 'BEHIND');
    assert.deepStrictEqual(report.notFound, []);
  });

  it('says so when the merge state stays unknown', () => {
    let asked = 0;
    const unknown = { mergeable: 'UNKNOWN', mergeStateStatus: 'UNKNOWN' };
    const report = collect({
      openPrs: () => [pr(20, 'feat/7-x', 'abc', unknown)],
      mergeState: () => {
        asked += 1;
        return unknown;
      },
    });
    assert.strictEqual(asked, UNKNOWN_RETRIES);
    assert.strictEqual(report.notFound.length, 1);
    assert.match(report.notFound[0]?.what ?? '', /PR #20 的合并状态/);
    assert.match(report.notFound[0]?.reason ?? '', /^没查到：.*UNKNOWN/);
  });

  it('describes worktrees: every issue, changes, commits that were not pushed', () => {
    const { path, branch } = startIssue(80);
    git(primary, 'config', `branch.${branch}.${ISSUES_KEY}`, '80 79');
    commitFile(path, 'src/live.py', 'changed\n');
    git(path, 'push', '--quiet', 'origin', branch);
    commitFile(path, 'src/new.py');
    writeFileSync(join(path, 'draft.txt'), 'x');
    const [worktree] = collect().worktrees ?? [];
    assert.deepStrictEqual(worktree, {
      path,
      branch,
      issues: [80, 79],
      uncommitted: 1,
      unpushed: 1,
      changedCount: 3,
      changed: ['src/live.py', 'src/new.py', 'draft.txt'],
    });
  });

  it('finds the worktree whose pull request is merged but not finished', () => {
    const { path, branch } = startIssue(7);
    const head = commitFile(path, 'src/live.py', 'branch\n');
    const mergedPrs = () => [{ number: 20, headRefName: branch, headRefOid: head }];
    const [worktree] = collect({ mergedPrs }).worktrees ?? [];
    assert.strictEqual(worktree?.mergedNotDone, 20);
    // The branch is gone on GitHub, but its commits are in the pull request.
    assert.strictEqual(worktree?.unpushed, 0);

    // The same branch with a new open pull request is still being worked on.
    const reopened = collect({ mergedPrs, openPrs: () => [pr(21, branch, head)] });
    assert.strictEqual(reopened.worktrees?.[0]?.mergedNotDone, undefined);
    assert.strictEqual(reopened.worktrees?.[0]?.pr, 21);
  });

  describe('a pull request merged after “Update branch” (#156)', () => {
    /** A merge commit that exists only on origin, as pull request 20's head. */
    function updatedOnGitHub() {
      const { path, branch } = startIssue(7);
      commitFile(path, 'src/live.py', 'branch\n');
      git(path, 'push', '--quiet', 'origin', branch);
      const other = join(root, 'other');
      git(root, 'clone', '--quiet', 'remote.git', other);
      git(other, 'config', 'user.name', 'Test');
      git(other, 'config', 'user.email', 'test@example.com');
      git(other, 'config', 'commit.gpgsign', 'false');
      git(other, 'switch', '--quiet', branch);
      const head = commitFile(other, 'src/updated.py');
      git(other, 'push', '--quiet', 'origin', 'HEAD:refs/pull/20/head');
      return { mergedPrs: () => [{ number: 20, headRefName: branch, headRefOid: head }] };
    }

    it('fetches the commit it compares with', () => {
      const report = collect(updatedOnGitHub());
      assert.strictEqual(report.worktrees?.[0]?.unpushed, 0);
      assert.deepStrictEqual(report.notFound, []);
    });

    it('says that the repository is not damaged when the commit cannot be fetched', () => {
      const github = updatedOnGitHub();
      git(join(root, 'remote.git'), 'update-ref', '-d', 'refs/pull/20/head');
      const report = collect(github);
      assert.strictEqual(report.worktrees?.[0]?.unpushed, null);
      assert.strictEqual(report.notFound.length, 1);
      assert.match(report.notFound[0]?.reason ?? '', /没有 PR #20 的最新提交.*仓库没有损坏/);
      assert.doesNotMatch(report.notFound[0]?.reason ?? '', /bad object/);
    });
  });

  it('does not report the primary checkout as the state of a half-deleted worktree (#156)', () => {
    const { path } = startIssue(7);
    rmSync(join(path, '.git'));
    const report = collect();
    assert.strictEqual(report.worktrees?.[0]?.uncommitted, null);
    assert.match(report.notFound[0]?.reason ?? '', /\.git 文件不在了/);
  });

  it('still describes the other worktrees when one directory is gone', () => {
    const { path } = startIssue(7);
    startIssue(8);
    rmSync(path, { recursive: true, force: true });
    const report = collect();
    assert.deepStrictEqual(
      report.worktrees?.map((worktree) => worktree.uncommitted),
      [null, 0],
    );
    assert.strictEqual(report.notFound.length, 1);
    assert.match(report.notFound[0]?.what ?? '', /worktrees[\\/]7 的状态/);
  });

  it('gives the state of every issue a dependency names, also closed and unknown ones', () => {
    /** @type {number[][]} */
    const asked = [];
    const report = collect({
      issues: () => [
        issue(79, { body: '依赖 #77（已合并）、#99；先做 #80。' }),
        issue(80, { comments: [{ body: '依赖 #78', createdAt: '2026-12-24T06:00:00Z' }] }),
      ],
      states: (numbers) => {
        asked.push(numbers);
        return new Map([
          [77, 'CLOSED'],
          [78, 'PR MERGED'],
        ]);
      },
    });
    assert.deepStrictEqual(asked, [[77, 78, 99]]);
    assert.deepStrictEqual(report.issues?.[0]?.dependencies, [
      {
        from: '正文',
        line: '依赖 #77（已合并）、#99；先做 #80。',
        states: { '#77': 'CLOSED', '#99': null, '#80': 'OPEN' },
      },
    ]);
    assert.deepStrictEqual(report.issues?.[1]?.dependencies?.[0]?.states, { '#78': 'PR MERGED' });
    assert.match(report.issues?.[1]?.dependencies?.[0]?.from ?? '', /^评论 2026-12-24$/);
    assert.match(report.notFound[0]?.what ?? '', /#99/);
  });

  it('marks issues that wait for a decision and issues that are never started', () => {
    const report = collect({
      issues: () => [
        issue(91, { body: '### 决定\n\n待决定\n\n### 验收标准\n\n- [ ] 1. x' }),
        issue(92, { body: '### 决定\n\n用户决定：A\n' }),
        issue(36, { title: '【功能】data：数据流程（跟踪 Issue）' }),
        issue(117, { title: '【维护】流程：改进收集箱（长期打开）——收集' }),
      ],
    });
    assert.deepStrictEqual(
      report.issues?.map(({ number, pendingDecision, tracking }) => [
        number,
        pendingDecision,
        tracking,
      ]),
      [
        [91, true, undefined],
        [92, undefined, undefined],
        [36, undefined, true],
        [117, undefined, true],
      ],
    );
  });

  it('marks the earliest milestone with open issues as the current one', () => {
    const milestone = (number, open) => ({
      title: `v${number}`,
      number,
      open,
      dueOn: '2027-01-20T00:00:00Z',
      description: '完成条件：x',
    });
    const report = collect({
      milestones: () => [milestone(3, 2), milestone(1, 0), milestone(2, 4)],
    });
    assert.deepStrictEqual(
      report.milestones?.filter((each) => each.current),
      [{ title: 'v2', current: true, open: 4, dueOn: '2027-01-20', conditions: '完成条件：x' }],
    );
  });

  it('finds files two issues are about, by their text or by what a worktree changes', () => {
    const { path } = startIssue(81);
    commitFile(path, 'src/other.py', 'changed\n');
    const report = collect({
      issues: () => [
        issue(79, { body: '改 `live.py` 和 `src/other.py`' }),
        issue(80, { body: '改 src/live.py' }),
        issue(81),
      ],
    });
    assert.deepStrictEqual(report.overlaps, [
      { file: 'src/live.py', mentionedBy: [79, 80] },
      { file: 'src/other.py', mentionedBy: [79], changedBy: [81] },
    ]);
  });
});

describe('queries that fail', () => {
  it('says what is missing and why, and prints everything else', () => {
    startIssue(7);
    const report = collect({
      openPrs: fail('HTTP 502'),
      issues: () => [issue(9)],
    });
    assert.strictEqual(report.pullRequests, null);
    assert.deepStrictEqual(report.notFound, [{ what: '开着的 PR', reason: '没查到：HTTP 502' }]);
    assert.strictEqual(report.worktrees?.length, 1);
    assert.strictEqual(report.issues?.length, 1);
  });

  it('does not call a branch finished while the open pull requests are unknown', () => {
    const { path, branch } = startIssue(7);
    const head = commitFile(path, 'src/live.py', 'branch\n');
    const report = collect({
      openPrs: fail('HTTP 502'),
      mergedPrs: () => [{ number: 20, headRefName: branch, headRefOid: head }],
    });
    assert.strictEqual(report.worktrees?.[0]?.mergedNotDone, null);
  });

  it('does not call a branch unmerged when the list of merged pull requests was cut off', () => {
    startIssue(7);
    const mergedPrs = () =>
      Array.from({ length: LIMITS.merged }, (_value, index) => ({
        number: index + 1,
        headRefName: `feat/${index + 100}-x`,
        headRefOid: 'abc',
      }));
    const report = collect({ mergedPrs });
    assert.strictEqual(report.worktrees?.[0]?.mergedNotDone, null);
    assert.match(report.notFound[0]?.what ?? '', /已合并的 PR/);
  });

  it('gives the reason of Git when the commit of a conflicting pull request is not here', () => {
    const report = collect({
      openPrs: () => [pr(20, 'feat/7-x', 'a'.repeat(40), { mergeable: 'CONFLICTING' })],
    });
    assert.strictEqual(report.pullRequests?.[0]?.conflicts, null);
    assert.match(report.notFound[0]?.reason ?? '', /git merge-tree 失败：./);
  });

  it('keeps the local facts when nothing can be reached', () => {
    startIssue(7);
    git(primary, 'remote', 'set-url', 'origin', '../missing.git');
    const offline = fail('no network');
    const report = collect({
      openPrs: offline,
      mergedPrs: offline,
      issues: offline,
      milestones: offline,
    });
    assert.strictEqual(report.notFound.length, 5);
    for (const { reason } of report.notFound) assert.match(reason, /^没查到：./);
    // The old origin/main would say "0 behind", which nobody knows.
    assert.strictEqual(report.mainCheckout?.behind, null);
    assert.strictEqual(report.milestones, null);
    assert.strictEqual(report.issues, null);
    assert.strictEqual(report.overlaps, null);
    // Not "not merged": it could not be asked.
    assert.strictEqual(report.worktrees?.[0]?.mergedNotDone, null);
    assert.strictEqual(report.worktrees?.[0]?.uncommitted, 0);
  });

  it('keeps the dependency lines when their states are missing', () => {
    const report = collect({
      issues: () => [issue(79, { body: '依赖 #77' })],
      states: fail('HTTP 502'),
    });
    assert.deepStrictEqual(report.issues?.[0]?.dependencies?.[0]?.states, { '#77': null });
    assert.strictEqual(report.notFound.length, 1);
  });

  it('says so when a list was cut off at its limit', () => {
    const report = collect({
      issues: () => Array.from({ length: LIMITS.issues }, (_value, index) => issue(index + 1)),
    });
    assert.match(report.notFound[0]?.reason ?? '', /只取了前 200 个/);
  });
});

/** Every file under a directory with its size and change time. */
function snapshot(dir) {
  return readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => {
      const path = join(entry.parentPath, entry.name);
      const { size, mtimeMs } = statSync(path);
      return `${path} ${size} ${mtimeMs}`;
    })
    .filter((line) => !/FETCH_HEAD/.test(line))
    .sort();
}

describe('read-only', () => {
  it('changes no file of the repository or its worktrees, not even for a conflict', () => {
    const { path, branch } = startIssue(7);
    const head = commitFile(path, 'src/live.py', 'branch\n');
    git(path, 'push', '--quiet', 'origin', branch);
    advanceMain('src/live.py', 'main\n');
    // The fetch is the one allowed change, so it happens before the first snapshot.
    git(primary, 'fetch', '--quiet', '--prune', 'origin');
    // A newer change time with the same content would make `git status` rewrite the index.
    writeFileSync(join(path, 'src/live.py'), readFileSync(join(path, 'src/live.py')));
    const before = snapshot(root);
    const report = collect({
      openPrs: () => [pr(20, branch, head, { mergeable: 'CONFLICTING' })],
    });
    assert.deepStrictEqual(report.pullRequests?.[0]?.conflicts, ['src/live.py']);
    assert.deepStrictEqual(snapshot(root), before);
  });
});

describe('reading texts', () => {
  it('quotes lines about dependencies and order', () => {
    const text = [
      '依赖：#89（主循环）',
      '先做 #80，再加表单',
      '先做标准 1',
      '名牌挡住了矿（#113）',
      '普通的一行 #5',
      '不能并行：#12 #7',
    ].join('\r\n');
    assert.deepStrictEqual(dependencyLines(text, 7), [
      { line: '依赖：#89（主循环）', numbers: [89] },
      { line: '先做 #80，再加表单', numbers: [80] },
      { line: '不能并行：#12 #7', numbers: [12] },
    ]);
  });

  it('shows that a long line was cut, and still reads its last number', () => {
    const [entry] = dependencyLines(`依赖 ${'很长'.repeat(200)} #80`, 1);
    assert.ok(entry?.line.endsWith('……'));
    assert.deepStrictEqual(entry?.numbers, [80]);
  });

  it('ignores the numbers of other repositories', () => {
    assert.deepStrictEqual(
      mentionedNumbers('#1、PR #2、Wakarito #3、dotfiles #4、owner/repo#5、#1'),
      [1, 2],
    );
  });

  it('finds files by path or by a name only one file has', () => {
    const files = ['a/SKILL.md', 'b/SKILL.md', 'web/templates/live.html', 'README.md'];
    assert.deepStrictEqual(
      mentionedFiles(
        'SKILL.md, `templates/live.html`, b\\SKILL.md, README.md, v0.2, none.py',
        files,
      ),
      ['README.md', 'b/SKILL.md', 'web/templates/live.html'],
    );
  });

  it('hints at criteria that need the game, without done or dropped ones', () => {
    const body = [
      '- [ ] 1. 单元测试',
      '- [ ] 2. 游戏内实测一次',
      '- [x] 3. 游戏内实测两次',
      '- [ ] 4. ~~另录一段~~（移出）',
      '- [ ] 5. 游戏内层的框',
    ].join('\n');
    assert.deepStrictEqual(gameCriteria(body), ['2. 游戏内实测一次']);
  });

  it('counts the acceptance boxes of a pull request only', () => {
    const body =
      '## 改动说明\n\n- [x] a\n\n## 用户验收\n\n- [x] 1. a\n- [ ] 2. b\n\n## 风险与后续\n\n- [ ] c';
    assert.strictEqual(acceptanceBoxes(body), '1/2');
    assert.strictEqual(acceptanceBoxes('## 验证（轻量通道）\n\nx'), undefined);
  });
});

describe('ciSummary', () => {
  const check = (name, conclusion, startedAt = '1', status = 'COMPLETED') => ({
    name,
    workflowName: 'CI',
    status,
    conclusion,
    startedAt,
  });

  it('tells failed, pending, passed and none apart', () => {
    assert.deepStrictEqual(ciSummary([]), { state: 'none' });
    assert.deepStrictEqual(ciSummary(null), { state: 'none' });
    assert.deepStrictEqual(ciSummary([check('a', 'SUCCESS'), check('b', 'SKIPPED')]), {
      state: 'passed',
    });
    assert.deepStrictEqual(ciSummary([check('a', 'SUCCESS'), check('b', '', '1', 'IN_PROGRESS')]), {
      state: 'pending',
      pending: ['b'],
    });
    assert.deepStrictEqual(
      ciSummary([check('a', 'FAILURE'), { context: 'old', state: 'PENDING' }]),
      {
        state: 'failed',
        failed: ['a'],
        pending: ['old'],
      },
    );
  });

  it('counts only the latest run of a check', () => {
    assert.deepStrictEqual(ciSummary([check('a', 'SUCCESS', '2'), check('a', 'FAILURE', '1')]), {
      state: 'passed',
    });
  });
});

describe('statusGithubCli', () => {
  /** @param {{ status: number, stdout?: string, stderr?: string, error?: Error }} result */
  const cli = (result) => statusGithubCli('.', /** @type {any} */ (() => result));

  it('reads issues and pull requests, although gh fails for a number that does not exist', () => {
    const stdout = JSON.stringify({
      data: {
        repository: {
          n1: { issue: 'CLOSED', stateReason: 'COMPLETED' },
          n2: { pr: 'MERGED' },
          n3: { issue: 'CLOSED', stateReason: 'NOT_PLANNED' },
          n4: null,
        },
      },
    });
    assert.deepStrictEqual(
      [...cli({ status: 1, stdout, stderr: 'Could not resolve' }).states([1, 2, 3, 4])],
      [
        [1, 'CLOSED'],
        [2, 'PR MERGED'],
        [3, 'CLOSED (NOT_PLANNED)'],
      ],
    );
  });

  it('passes on why gh failed', () => {
    const broken = cli({ status: 4, stdout: '', stderr: 'not logged in' });
    assert.throws(() => broken.openPrs(), /gh pr list 失败：not logged in/);
    assert.throws(() => broken.states([1]), /not logged in/);
    const missing = cli({ status: 1, error: new Error('spawn gh ENOENT') });
    assert.throws(() => missing.issues(), /ENOENT/);
  });

  it('only runs commands that read', () => {
    /** @type {string[][]} */
    const calls = [];
    const run = (/** @type {string} */ _program, /** @type {string[]} */ args) => {
      calls.push(args);
      return { status: 0, stdout: '{"data":{"repository":{}}}', stderr: '' };
    };
    const hub = statusGithubCli('.', /** @type {any} */ (run));
    hub.openPrs();
    hub.mergeState(1);
    hub.mergedPrs();
    hub.issues();
    hub.milestones();
    hub.states([1]);
    assert.deepStrictEqual(
      calls.map(([group, action]) => `${group} ${action?.split('?')[0]}`),
      [
        'pr list',
        'pr view',
        'pr list',
        'issue list',
        'api repos/{owner}/{repo}/milestones',
        'api graphql',
      ],
    );
    assert.ok(calls.every((args) => !args.includes('-X') && !args.includes('--method')));
    assert.match(calls.at(-1)?.at(-1) ?? '', /^query=query\(/);
  });
});

describe('format', () => {
  it('prints valid JSON with one line per list entry', () => {
    const report = { checkedAt: 'now', empty: [], none: null, issues: [{ a: [1, 2] }, { a: [] }] };
    const text = format(report);
    assert.deepStrictEqual(JSON.parse(text), report);
    assert.match(text, /^ {2}\{"a":\[1,2\]\},$/m);
  });
});
