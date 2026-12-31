import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { cpSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { describe, it } from 'node:test';
import {
  describeRole,
  describeUnfinished,
  describeWorkspace,
  fromMsysPath,
  mergedBranches,
  parseStatements,
  placeOf,
  refuseCommand,
  refuseEdit,
  unfinishedWorktrees,
} from './claude-hooks.mjs';
import { issueOfBranch, issuesOfBranch, listWorktrees, primaryRoot } from './workspace.mjs';

describe('project permissions', () => {
  it('asks the user every time before fighting is authorised (#140)', () => {
    const file = join(dirname(fileURLToPath(import.meta.url)), '..', '.claude', 'settings.json');
    const { ask, allow } = JSON.parse(readFileSync(file, 'utf8')).permissions;
    assert.ok(ask.includes('mcp__workbench__authorise_fighting'));
    assert.ok(!allow.some((rule) => rule.includes('authorise_fighting') || rule.includes('*')));
  });
});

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

const SCRIPT = fileURLToPath(new URL('./claude-hooks.mjs', import.meta.url));
const REPO = dirname(dirname(SCRIPT));

// A made-up layout, so the rules can be tested without real repositories:
// the primary checkout, the worktree of issue 42, and a directory of some other project.
const PRIMARY = resolve('/work/repo');
const WORKTREE = resolve('/work/repo-42');
const OTHER = resolve('/work/other-project');
// The same directories as they are written in a Bash command: with forward slashes.
const slashes = (/** @type {string} */ path) => path.split(sep).join('/');
const P = slashes(PRIMARY);
const W = slashes(WORKTREE);
const O = slashes(OTHER);

/** @param {string} dir */
function place(dir) {
  const path = resolve(dir);
  const inside = (/** @type {string} */ root) => path === root || path.startsWith(root + sep);
  if (inside(WORKTREE)) return 'worktree';
  if (inside(PRIMARY)) return 'primary';
  return 'elsewhere';
}

const inPrimary = (/** @type {string} */ command) => refuseCommand(command, PRIMARY, place);
const inWorktree = (/** @type {string} */ command) => refuseCommand(command, WORKTREE, place);
const inOther = (/** @type {string} */ command) => refuseCommand(command, OTHER, place);

describe('parseStatements', () => {
  it('splits at &&, ||, ;, | and line breaks, and drops quotes', () => {
    assert.deepStrictEqual(parseStatements('cd "a b" && git status; echo \'x y\' | cat\nls'), [
      ['cd', 'a b'],
      ['git', 'status'],
      ['echo', 'x y'],
      ['cat'],
      ['ls'],
    ]);
  });

  it('ignores the body of a here-document and of a PowerShell here-string', () => {
    const bash = "cat > msg.txt <<'EOF'\ngit push origin main\nEOF\ngit status";
    assert.deepStrictEqual(parseStatements(bash), [
      ['cat', '>', 'msg.txt'],
      ['git', 'status'],
    ]);
    const powershell = "Set-Content msg.txt @'\ngit push origin main\n'@\ngit status";
    assert.deepStrictEqual(parseStatements(powershell), [
      ['Set-Content', 'msg.txt', ''],
      ['git', 'status'],
    ]);
  });
});

describe('in the primary checkout', () => {
  each([
    'git commit -m x',
    'git switch -c fix/1-x',
    'git checkout main',
    'git stash',
    'git reset --hard HEAD~1',
    'git merge fix/1-x',
    'git pull',
    'git add -A && git commit -m x',
    'git -c user.name=x commit -m y',
    'GIT_EDITOR=true git rebase main',
    '(git commit -m x)',
  ])('refuses %s', (command) => {
    const reason = inPrimary(command);
    assert.ok(reason.includes('不能在主目录里运行 git'));
    assert.ok(reason.includes('/start'));
  });

  each([
    'git status',
    'git fetch origin --prune',
    'git pull --ff-only',
    'git merge --ff-only origin/main',
    'git worktree add ../repo-7 -b fix/7-x origin/main',
    'git branch -D fix/7-x',
    'git log --oneline -3',
    'node scripts/workspace.mjs start 7 fix x',
    'echo "git commit is only text here"',
  ])('allows %s', (command) => {
    assert.strictEqual(inPrimary(command), undefined);
  });

  // Uses of a state-changing subcommand that only look, try or explain (Wakarito #47).
  each([
    'git stash list',
    'git stash show',
    'git stash show -p stash@{0}',
    'git clean -n',
    'git clean -nd',
    'git clean --dry-run',
    'git add --dry-run .',
    'git add -n .',
    'git rm --dry-run x',
    'git mv -n a b',
    'git commit --dry-run',
    'git commit --dry-run -m x',
    'git clean -n -e build',
    'git apply --check x.patch',
    'git apply --stat x.patch',
    'git checkout --help',
    'git reset -h',
    'git merge --help',
    'git restore --help',
    'git branch -m --help',
  ])('allows the read-only %s', (command) => {
    assert.strictEqual(inPrimary(command), undefined);
  });

  each([
    'git stash',
    'git stash pop',
    'git stash push -m wip',
    'git stash drop',
    'git clean -fd',
    'git clean -f',
    'git add .',
    'git apply x.patch',
    'git apply --check --apply x.patch',
    'git commit -m x',
    // In `git commit`, -n means --no-verify (skip the hooks), not a dry run.
    'git commit -n -m x',
    'git reset --hard',
    // After `--` come file names, which may look like options.
    'git add -- --dry-run',
    'git rm -- -n',
    'git stash -- list',
    // The word after an option that takes a value is the value, here the commit message.
    'git commit -m --dry-run',
    'git commit -m --help',
    'git commit -am -h',
    'git commit --message --dry-run',
    'git clean -fd -e -n',
    'git stash push -m list',
  ])('still refuses %s', (command) => {
    assert.ok(inPrimary(command).includes('不能在主目录里运行 git'));
  });

  it('refuses a bare push, because the current branch there is main', () => {
    assert.ok(inPrimary('git push').includes('不能从这里推送'));
    assert.ok(inPrimary('git push origin').includes('不能从这里推送'));
  });
});

describe('which directory a command runs in', () => {
  it('follows cd, also in Git Bash and PowerShell spellings', () => {
    assert.strictEqual(inPrimary(`cd ${W} && git commit -m x`), undefined);
    assert.ok(inWorktree(`cd ${P} && git commit -m x`).includes('不能在主目录里运行'));
    // PowerShell paths use backslashes, which are not escape characters there.
    const powershell = `Set-Location ${WORKTREE}; git commit -m x`;
    assert.strictEqual(refuseCommand(powershell, PRIMARY, place, 'powershell'), undefined);
    assert.ok(inWorktree('cd ../repo && git switch -c x').includes('不能在主目录里运行'));
  });

  it('follows git -C', () => {
    assert.ok(inWorktree(`git -C ${P} commit -m x`).includes('不能在主目录里运行'));
    assert.strictEqual(inPrimary(`git -C ${W} commit -m x`), undefined);
  });

  it('reads the Git Bash spelling /f/dir as F:/dir, on Windows only', () => {
    assert.strictEqual(
      fromMsysPath('/f/src/albion-gather-lab', 'win32'),
      'f:/src/albion-gather-lab',
    );
    assert.strictEqual(fromMsysPath('/f', 'win32'), 'f:/');
    assert.strictEqual(fromMsysPath('/home/runner/work', 'win32'), '/home/runner/work');
    assert.strictEqual(
      fromMsysPath('/f/src/albion-gather-lab', 'linux'),
      '/f/src/albion-gather-lab',
    );
  });

  it('judges the statement after a cd in the directory the cd names', () => {
    const seen = /** @type {string[]} */ ([]);
    refuseCommand(`cd ${W} && git status`, OTHER, (dir) => {
      seen.push(dir);
      return 'elsewhere';
    });
    assert.deepStrictEqual(seen, [WORKTREE]);
  });

  it('leaves other repositories alone', () => {
    assert.strictEqual(inOther('git commit -m x && git push origin main'), undefined);
    assert.strictEqual(inPrimary(`cd ${O} && git push --force origin main`), undefined);
  });

  it('stops judging by place when the text does not say where a cd leads', () => {
    assert.strictEqual(inPrimary('cd "$WORKTREE" && git commit -m x'), undefined);
    assert.strictEqual(inPrimary('cd ~/somewhere && git commit -m x'), undefined);
    assert.strictEqual(inPrimary('cd - && git commit -m x'), undefined);
    // Rules that do not depend on the place still apply.
    assert.ok(inPrimary('cd "$WORKTREE" && gh auth switch').includes('由用户本人操作'));
  });

  it('returns to the earlier directory on popd', () => {
    const command = `pushd ${W}; npm test; popd; git commit -m x`;
    assert.ok(inPrimary(command).includes('不能在主目录里运行'));
    assert.strictEqual(inPrimary(`pushd ${W}; git commit -m x; popd`), undefined);
  });
});

describe('how a command can be written', () => {
  each([
    'command git commit -m x',
    'env GIT_EDITOR=true git commit -m x',
    '"C:/Program Files/Git/cmd/git.exe" commit -m x',
    'git.exe commit -m x',
    'git clean -fdx',
    'git branch -f main abc1234',
    'git branch -m main old-main',
  ])('still refuses %s in the primary checkout', (command) => {
    assert.ok(inPrimary(command).includes('不能在主目录里运行 git'));
  });

  it('does not split at a separator inside a string with escaped quotes', () => {
    assert.strictEqual(inPrimary('echo "say \\"hi\\"; git commit is only text"'), undefined);
    const powershell = 'Write-Output "say `"hi`"; git commit is only text"';
    assert.strictEqual(refuseCommand(powershell, PRIMARY, place, 'powershell'), undefined);
  });

  it('skips comments, so an apostrophe in one cannot hide the next line', () => {
    assert.ok(
      inWorktree("# don't forget the tests\ngit push origin main").includes('不能推送到 main'),
    );
    assert.strictEqual(inPrimary('git status # then git commit'), undefined);
  });

  it('joins a line that ends with an escaped line break', () => {
    assert.ok(inWorktree('git push \\\n  origin main').includes('不能推送到 main'));
  });
});

describe('pushing', () => {
  it('allows pushing an issue branch by name from its worktree', () => {
    assert.strictEqual(inWorktree('git push -u origin chore/42-claude-hooks'), undefined);
    assert.strictEqual(
      inWorktree('git push --force-with-lease origin chore/42-claude-hooks'),
      undefined,
    );
    assert.strictEqual(inWorktree('git push --dry-run origin chore/42-claude-hooks'), undefined);
  });

  each([
    ['git push origin main', '不能推送到 main'],
    ['git push origin HEAD:main', '不能推送到 main'],
    ['git push origin :main', '不能推送到 main'],
    ['git push origin fix/1-x:refs/heads/main', '不能推送到 main'],
    ['git push -u origin HEAD', '不写 HEAD'],
    ['git push --force origin fix/1-x', '--force-with-lease'],
    ['git push -f origin fix/1-x', '--force-with-lease'],
    ['git push -uf origin fix/1-x', '--force-with-lease'],
    ['git push origin +fix/1-x', '--force-with-lease'],
    ['git push --all origin', '--all'],
    ['git push --mirror', '--all'],
  ])('refuses %s from a worktree', (command, reason) => {
    assert.ok(inWorktree(command).includes(reason));
  });
});

describe('gh', () => {
  each(['gh auth switch', 'gh auth login --web', 'gh auth logout'])(
    'refuses %s everywhere',
    (command) => {
      assert.ok(inWorktree(command).includes('由用户本人操作'));
      assert.ok(inOther(command).includes('由用户本人操作'));
    },
  );

  it('refuses merging a pull request of this repository', () => {
    assert.ok(inWorktree('gh pr merge 45 --squash').includes('合并 PR 由用户执行'));
    assert.ok(inPrimary('gh pr merge').includes('合并 PR 由用户执行'));
    assert.strictEqual(inOther('gh pr merge 3'), undefined);
    assert.ok(
      inWorktree('gh -R koukenhouhome/albion-gather-lab pr merge 45').includes(
        '合并 PR 由用户执行',
      ),
    );
    assert.ok(
      inWorktree('gh --repo koukenhouhome/albion-gather-lab pr merge 45').includes(
        '合并 PR 由用户执行',
      ),
    );
  });

  each(['gh auth status', 'gh pr create --base main', 'gh pr view 45', 'gh api user'])(
    'allows %s',
    (command) => {
      assert.strictEqual(inWorktree(command), undefined);
    },
  );
});

describe('refuseEdit', () => {
  const tracked = () => false;

  it('refuses a file of the primary checkout, given as an absolute or a relative path', () => {
    assert.ok(
      refuseEdit(join(PRIMARY, 'docs', 'a.md'), WORKTREE, place, tracked).includes(
        '不能编辑主目录里的文件',
      ),
    );
    assert.ok(refuseEdit('docs/a.md', PRIMARY, place, tracked).includes('不能编辑主目录里的文件'));
  });

  it('allows files in a worktree and outside the repository', () => {
    assert.strictEqual(
      refuseEdit(join(WORKTREE, 'docs', 'a.md'), PRIMARY, place, tracked),
      undefined,
    );
    assert.strictEqual(refuseEdit(join(OTHER, 'notes.md'), PRIMARY, place, tracked), undefined);
  });

  it('allows a file that Git ignores in the primary checkout', () => {
    const file = join(PRIMARY, '.claude', 'settings.local.json');
    assert.strictEqual(
      refuseEdit(file, PRIMARY, place, () => true),
      undefined,
    );
  });
});

describe('issueOfBranch', () => {
  it('reads the issue number from a branch named <type>/<number>-<name>', () => {
    assert.strictEqual(issueOfBranch('chore/50-session-per-issue'), 50);
    assert.strictEqual(issueOfBranch('fix/7-popup-missing'), 7);
  });

  it('gives nothing for names that do not follow the convention', () => {
    for (const branch of ['main', 'claude/quirky-name', 'fix/popup-missing', 'fix/0-x', '50-x']) {
      assert.strictEqual(issueOfBranch(branch), undefined, branch);
    }
    assert.strictEqual(issueOfBranch('（游离的 HEAD）'), undefined);
  });
});

describe('describeRole', () => {
  it('calls a session in the primary checkout the coordinating session', () => {
    const line = describeRole('primary', 'main');
    assert.ok(line.includes('调度会话'));
    assert.ok(line.includes('当前目录是主目录，分支：main'));
    assert.ok(line.includes('默认做法，不强制'));
    assert.ok(!line.includes('专属会话，只处理'));
    // An issue's session may start here too; its handover text decides (#149).
    assert.ok(line.includes('以它为准') && line.includes('EnterWorktree'));
  });

  it("calls a session in a worktree the issue's own session, with the issue number", () => {
    const line = describeRole('worktree', 'chore/50-session-per-issue');
    assert.ok(line.includes('这是 Issue #50 的专属会话，只处理这个 Issue'));
    assert.ok(line.includes('分支：chore/50-session-per-issue'));
    assert.ok(!line.includes('调度会话'));
    assert.ok(!line.includes('读不出 Issue 编号'));
  });

  it('names every issue of a shared worktree, main issue first (#115 标准 6)', () => {
    const line = describeRole('worktree', 'feat/80-example', [80, 79]);
    assert.ok(line.includes('这是 Issue #80、#79 的专属会话，只处理这 2 个 Issue'));
    assert.ok(line.includes('命令里用主编号 80'));
    assert.strictEqual(
      describeRole('worktree', 'feat/80-example', [80]),
      describeRole('worktree', 'feat/80-example'),
    );
  });

  it('falls back to a line without a number when the branch name has none', () => {
    for (const branch of ['claude/quirky-name', '（游离的 HEAD）']) {
      const line = describeRole('worktree', branch);
      assert.ok(line.includes('这是一个 Issue 的专属会话'));
      assert.ok(line.includes('读不出 Issue 编号'));
      assert.ok(!line.includes('#'));
    }
  });
});

describe('unfinishedWorktrees', () => {
  const worktrees = [
    { path: PRIMARY, branch: 'main' },
    { path: WORKTREE, branch: 'feat/42-merged-already' },
    { path: resolve('/work/repo-43'), branch: 'fix/43-still-open' },
    { path: resolve('/work/repo-44'), branch: undefined },
    { path: resolve('/work/repo-45'), branch: 'claude/no-number' },
  ];

  it('lists the worktrees whose branch has a merged pull request', () => {
    const merged = ['feat/42-merged-already', 'claude/no-number', 'docs/9-long-gone'];
    assert.deepStrictEqual(unfinishedWorktrees(worktrees, merged, PRIMARY), [
      { path: WORKTREE, branch: 'feat/42-merged-already', issue: 42 },
      { path: resolve('/work/repo-45'), branch: 'claude/no-number', issue: undefined },
    ]);
  });

  it('never lists the primary checkout, main or a detached worktree', () => {
    const merged = ['main', 'feat/42-merged-already'];
    const odd = [
      { path: PRIMARY, branch: 'feat/42-merged-already' },
      { path: resolve('/work/repo-44'), branch: undefined },
      { path: resolve('/work/repo-46'), branch: 'main' },
    ];
    assert.deepStrictEqual(unfinishedWorktrees(odd, merged, PRIMARY), []);
  });

  it('lists nothing when nothing is merged', () => {
    assert.deepStrictEqual(unfinishedWorktrees(worktrees, [], PRIMARY), []);
  });
});

describe('describeUnfinished', () => {
  it('says nothing when every worktree is still in use', () => {
    assert.deepStrictEqual(describeUnfinished([]), []);
  });

  it('suggests /done with the issue number, and asks when there is none', () => {
    const lines = describeUnfinished([
      { path: WORKTREE, branch: 'feat/42-merged-already', issue: 42 },
      { path: OTHER, branch: 'claude/no-number', issue: undefined },
    ]);
    assert.ok(lines[0].includes('已有合并的 PR，但还没有收尾'));
    assert.ok(lines[0].includes('不要自己运行'));
    assert.ok(lines[1].includes('/done 42'));
    assert.ok(lines[1].includes(WORKTREE));
    assert.ok(lines[2].includes('读不出 Issue 编号'));
  });
});

describe('mergedBranches', () => {
  /**
   * A stand-in for spawnSync that records the call and returns a fixed result.
   * @param {Partial<{ status: number | null, stdout: string, error: Error }>} result
   * @param {unknown[][]} [calls]
   */
  const fake = (result, calls = []) =>
    /** @type {any} */ (
      (/** @type {unknown[]} */ ...args) => {
        calls.push(args);
        return { status: 0, stdout: '', ...result };
      }
    );

  it('asks GitHub once, with a timeout, and returns the head branch names', () => {
    /** @type {unknown[][]} */
    const calls = [];
    const stdout = JSON.stringify([{ headRefName: 'feat/42-a' }, { headRefName: 'fix/43-b' }]);
    assert.deepStrictEqual(mergedBranches(PRIMARY, fake({ stdout }, calls)), [
      'feat/42-a',
      'fix/43-b',
    ]);
    assert.strictEqual(calls.length, 1);
    const [command, args, options] = /** @type {[string, string[], { timeout: number }]} */ (
      calls[0]
    );
    assert.strictEqual(command, 'gh');
    assert.deepStrictEqual(args.slice(0, 4), ['pr', 'list', '--state', 'merged']);
    assert.ok(options.timeout > 0);
    assert.ok(options.timeout < 15000);
  });

  it('gives up quietly when gh is missing, signed out, too slow or prints nonsense', () => {
    const failures = [
      { status: null, error: Object.assign(new Error('spawn gh ENOENT'), { code: 'ENOENT' }) },
      { status: 1, stdout: '' },
      {
        status: null,
        error: Object.assign(new Error('spawnSync gh ETIMEDOUT'), { code: 'ETIMEDOUT' }),
      },
      { status: 0, stdout: 'not json' },
      { status: 0, stdout: '{"headRefName":"feat/42-a"}' },
    ];
    for (const failure of failures) {
      assert.strictEqual(
        mergedBranches(PRIMARY, fake(failure)),
        undefined,
        JSON.stringify(failure),
      );
    }
  });

  it('skips entries without a branch name', () => {
    const stdout = JSON.stringify([{ headRefName: 'feat/42-a' }, {}, null, { headRefName: 7 }]);
    assert.deepStrictEqual(mergedBranches(PRIMARY, fake({ stdout })), ['feat/42-a']);
  });
});

describe('with the real repository', () => {
  it('starts the description with the role of the session', () => {
    // CI runs in the primary checkout, a developer usually in a worktree: accept either, but
    // expect exactly the line for this checkout's own branch.
    const head = spawnSync('git', ['symbolic-ref', '--quiet', '--short', 'HEAD'], {
      cwd: REPO,
      encoding: 'utf8',
    });
    const branch = head.stdout.trim() || '（游离的 HEAD）';
    const here = placeOf(REPO) === 'primary' ? 'primary' : 'worktree';
    const description = describeWorkspace(REPO, { merged: () => undefined });
    assert.strictEqual(
      description?.split('\n')[1],
      describeRole(here, branch, issuesOfBranch(REPO, branch)),
    );
  });

  it('recognises its own checkout and nothing else', () => {
    assert.ok(['primary', 'worktree'].includes(placeOf(REPO)));
    assert.strictEqual(placeOf(join(REPO, 'scripts', 'not', 'created', 'yet')), placeOf(REPO));
    assert.strictEqual(placeOf(tmpdir()), 'elsewhere');
  });

  it('describes the workspace inside the repository and stays silent outside', () => {
    const offline = { merged: () => undefined };
    assert.ok(describeWorkspace(REPO, offline).includes('工作树列表'));
    assert.strictEqual(describeWorkspace(tmpdir(), offline), undefined);
  });

  it('asks GitHub about merged branches only in the primary checkout', () => {
    /** @type {string[]} */
    const asked = [];
    const merged = (/** @type {string} */ cwd) => {
      asked.push(cwd);
      return undefined;
    };
    const description = describeWorkspace(REPO, { merged });
    // When GitHub cannot be asked, the rest of the description is unchanged.
    assert.ok(description.includes('工作树列表'));
    assert.ok(!description.includes('还没有收尾'));
    if (placeOf(REPO) === 'worktree') assert.deepStrictEqual(asked, []);
  });

  it('reminds of merged worktrees in the primary checkout, never of the primary itself', () => {
    // Read-only: the primary checkout is only described, never changed.
    const primary = primaryRoot(REPO);
    const worktrees = listWorktrees(primary);
    const branches = worktrees.flatMap(({ branch }) => (branch ? [branch] : []));
    const description = describeWorkspace(primary, { merged: () => branches }) ?? '';
    // CI has only the primary checkout, so there is nothing to remind of there.
    const others = worktrees.filter(({ branch }) => branch && branch !== 'main');
    assert.strictEqual(description.includes('还没有收尾'), others.length > 0);
    for (const { branch } of others) assert.ok(description.includes(`（${branch}）`));
    assert.doesNotMatch(description, /（main）/);
  });
});

describe('a worktree inside the primary checkout (#156 标准 5)', () => {
  it('is a worktree, while the files around it still belong to the primary checkout', async () => {
    const root = realpathSync(mkdtempSync(join(tmpdir(), 'hooks-')));
    try {
      // The hooks only know the repository they are in, so this one gets its own copy of them.
      const repo = join(root, 'repo');
      cpSync(join(REPO, 'scripts'), join(repo, 'scripts'), { recursive: true });
      writeFileSync(join(repo, '.gitignore'), '.claude/worktrees/\n');
      const git = (/** @type {string[]} */ ...args) => {
        const result = spawnSync('git', args, { cwd: repo, encoding: 'utf8' });
        assert.strictEqual(result.status, 0, result.stderr);
      };
      git('init', '--quiet', '-b', 'main');
      git('add', '.');
      const user = ['-c', 'user.name=Test', '-c', 'user.email=test@example.com'];
      git(...user, '-c', 'commit.gpgsign=false', 'commit', '--quiet', '-m', 'init');
      const worktree = join(repo, '.claude', 'worktrees', '7');
      git('worktree', 'add', '--quiet', '-b', 'chore/7-x', worktree);
      const hooks = await import(pathToFileURL(join(repo, 'scripts', 'claude-hooks.mjs')).href);

      const inside = join(worktree, 'scripts', 'workspace.mjs');
      const outside = join(repo, 'scripts', 'workspace.mjs');
      for (const cwd of [worktree, repo]) {
        assert.strictEqual(hooks.refuseEdit(inside, cwd), undefined);
        assert.match(hooks.refuseEdit(outside, cwd) ?? '', /不能编辑主目录里的文件/);
      }
      assert.strictEqual(hooks.refuseEdit(join(worktree, 'new', 'file.md'), repo), undefined);
      assert.strictEqual(hooks.refuseCommand('git commit -m x', worktree), undefined);
      assert.match(hooks.refuseCommand('cd ../../.. && git commit -m x', worktree) ?? '', /主目录/);
      assert.match(hooks.refuseCommand('git commit -m x', repo) ?? '', /主目录/);
      assert.match(hooks.describeWorkspace(worktree), /Issue #7 的专属会话/);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe('command line', () => {
  /**
   * Runs the script the way Claude Code does: the event as JSON on stdin.
   * @param {string} mode
   * @param {string} stdin
   */
  function hook(mode, stdin) {
    const result = spawnSync(process.execPath, [SCRIPT, mode], { input: stdin, encoding: 'utf8' });
    return { code: result.status, stdout: result.stdout.trim(), stderr: result.stderr };
  }
  const event = (/** @type {Record<string, unknown>} */ toolInput) =>
    JSON.stringify({ cwd: tmpdir(), tool_name: 'Bash', tool_input: toolInput });

  it('pre-command prints a deny decision and exits 0', () => {
    const { code, stdout } = hook('pre-command', event({ command: 'gh auth switch' }));
    assert.strictEqual(code, 0);
    assert.partialDeepStrictEqual(JSON.parse(stdout).hookSpecificOutput, {
      hookEventName: 'PreToolUse',
      permissionDecision: 'deny',
    });
    assert.ok(JSON.parse(stdout).hookSpecificOutput.permissionDecisionReason.includes('gh auth'));
  });

  it('prints nothing when it has no objection', () => {
    assert.partialDeepStrictEqual(hook('pre-command', event({ command: 'git status' })), {
      code: 0,
      stdout: '',
    });
    assert.partialDeepStrictEqual(hook('pre-edit', event({ file_path: join(tmpdir(), 'x.txt') })), {
      code: 0,
      stdout: '',
    });
    assert.partialDeepStrictEqual(hook('session-start', JSON.stringify({ cwd: tmpdir() })), {
      code: 0,
      stdout: '',
    });
  });

  it('session-start adds the workspace description as context', () => {
    const { code, stdout } = hook('session-start', JSON.stringify({ cwd: REPO }));
    assert.strictEqual(code, 0);
    assert.ok(JSON.parse(stdout).hookSpecificOutput.additionalContext.includes('工作区状态'));
  });

  it('reads a PowerShell command with PowerShell rules', () => {
    const stdin = JSON.stringify({
      cwd: tmpdir(),
      tool_name: 'PowerShell',
      tool_input: { command: 'Set-Location C:\\Temp; gh auth logout' },
    });
    assert.partialDeepStrictEqual(
      JSON.parse(hook('pre-command', stdin).stdout).hookSpecificOutput,
      {
        permissionDecision: 'deny',
      },
    );
  });

  each(['not json', '', '{"tool_input": 5}'])(
    'fails open on unusable input %j: exit 0, no decision',
    (stdin) => {
      const { code, stdout } = hook('pre-command', stdin);
      assert.strictEqual(code, 0);
      assert.strictEqual(stdout, '');
    },
  );
});
