// @ts-check
// One issue = one branch = one worktree under the primary checkout's .claude/worktrees (Wakarito ADR 0016,
// adopted by ADR 0003; the place: #156).
// The primary checkout stays on main and is never edited; all work happens in the issue's worktree.
//
//   node scripts/workspace.mjs start <issue> <type> <slug> [--with <issue>[,<issue>...]]
//        [--allow-milestone] [--allow-pending]
//        checks the GitHub account and the issue, then creates the branch and the worktree from
//        origin/main with its .work/ scratch folders, runs npm ci and uv sync side by side, and
//        assigns the issue; prints how long each step took (#82). --with puts more issues into the
//        same worktree and pull request (#115): the first one is the main issue and names both
//   node scripts/workspace.mjs check <issue>
//        exit 0 only inside that issue's worktree, on its branch
//   node scripts/workspace.mjs done <issue>... [--dry-run] [--since <commit>]
//        after the PR is merged: remove the worktree and branch, fast-forward the primary checkout
//        and verify that nothing is left. --dry-run only checks and prints JSON; a run that
//        stopped half way can be repeated and finishes the job (#16, #156)
//
// For issue 41 of a repository at D:\src\albion-gather-lab, `start 41 chore worktree-guards` creates the
// branch chore/41-worktree-guards in D:\src\albion-gather-lab\.claude\worktrees\41. Worktrees created
// before #156 are siblings (D:\src\albion-gather-lab-41); check and done still know them. Every command
// works from any worktree.
import { spawn, spawnSync } from 'node:child_process';
import {
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  realpathSync,
  renameSync,
  rmSync,
  unlinkSync,
} from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseSections, parseSubsections } from './check-pr.mjs';

export const TYPES = ['feat', 'fix', 'docs', 'refactor', 'test', 'chore', 'build', 'ci', 'perf'];

/**
 * The worktree's scratch folders under `.work/`, which the root .gitignore excludes (Wakarito ADR 0032, adopted by ADR 0003):
 * screenshots before and after the change, and drafts of the PR body, commit messages and PR
 * comments. Ignored files do not stop `git worktree remove`, so they go away with the worktree.
 */
export const WORK_DIRS = ['evidence/before', 'evidence/after', 'drafts'];

/**
 * The recycle folder next to the primary checkout (#16, 做法 9). uv installs packages as hard links
 * to its cache, so one `.pyd` is the same file in every worktree's `.venv`; a Python process of
 * another worktree that loaded it keeps Git from deleting any of them. Node can delete the links of
 * a file loaded elsewhere (#156), but not one loaded through this very path. Windows does allow
 * moving a loaded file, so such files are moved here (same volume as the worktrees) and the folder
 * is emptied on the next `start` or `done`. It is outside every checkout.
 */
export const TRASH_DIR = '.agl-trash';

/** Top-level folders of a worktree whose files may be moved to the recycle folder: ignored, rebuilt by npm ci and uv sync. */
export const TRASHABLE = ['.venv', 'node_modules'];

/** The folders whose change means the session runs outdated skills, hooks or scripts (#16, 做法 5). */
export const TOOLING_DIRS = ['.claude/', 'scripts/', '.githooks/'];

/** Marks the PR comment that records the post-merge checks of `/done`, so a rerun can skip them (#16, 做法 4). */
export const DONE_MARKER = '<!-- done-checks -->';

/**
 * The branch setting that lists every issue of a worktree shared by several (#115), main issue
 * first: `branch.<branch>.aglIssues` = "80 79". All worktrees read the same configuration, and
 * `git branch -D` removes it with the branch. A branch with one issue does not have it.
 */
export const ISSUES_KEY = 'aglIssues';

/**
 * The branch setting `done` writes once every check has passed, right before it changes anything
 * (#156): it tells a run that continues a stopped one from a first run. `git branch -D` removes it.
 */
export const DONE_KEY = 'aglDone';

/** Where worktrees live, relative to the primary checkout; ignored by Git (#156). */
export const WORKTREES_DIR = '.claude/worktrees';

/**
 * Starts the reason of the lock `start` puts on a worktree, so `done` opens only its own locks.
 * The lock keeps Claude Code's periodic cleanup of .claude/worktrees away (#156).
 */
export const LOCK_PREFIX = 'workspace.mjs:';

/** Another process may let go of a file or a folder a moment later. */
const RECURSIVE = { recursive: true, maxRetries: 3, retryDelay: 100 };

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
 * Where `start` creates the worktree of an issue: inside .claude/worktrees, the only place a
 * session may enter without asking the user (#156).
 * @param {string} primary
 * @param {string} issue
 */
export function worktreePath(primary, issue) {
  return join(primary, WORKTREES_DIR, validIssue(issue));
}

/**
 * Where worktrees were created before #156: next to the primary checkout.
 * @param {string} primary
 * @param {string} issue
 */
export function legacyWorktreePath(primary, issue) {
  return join(dirname(primary), `${basename(primary)}-${validIssue(issue)}`);
}

/**
 * The worktree of an issue, wherever it is: the registered one, else a directory that is still
 * there, else the place where `start` would create it.
 * @param {string} primary
 * @param {string} issue
 */
export function findWorktree(primary, issue) {
  const places = [worktreePath(primary, issue), legacyWorktreePath(primary, issue)];
  const registered = listWorktrees(primary);
  return (
    places.find((place) => registered.some((entry) => samePath(entry.path, place))) ??
    places.find((place) => existsSync(place)) ??
    worktreePath(primary, issue)
  );
}

/**
 * Whether a path leads somewhere else through a symbolic link or a junction. Deleting it would
 * then delete files outside the worktree.
 * @param {string} base a directory that is trusted, links or not
 * @param {string} path inside `base`
 */
function leadsElsewhere(base, path) {
  if (!existsSync(path)) return isLink(path);
  const inside = relative(base, path);
  if (inside === '' || inside.startsWith('..') || isAbsolute(inside)) return true;
  const expected = join(realpathSync.native(base), inside);
  return canonical(path) !== (process.platform === 'win32' ? expected.toLowerCase() : expected);
}

/** @param {string} path */
function isLink(path) {
  return lstatSync(path, { throwIfNoEntry: false })?.isSymbolicLink() ?? false;
}

/** @param {string} primary */
export const trashPath = (primary) => join(dirname(primary), TRASH_DIR);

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

/** @param {readonly (string | number)[]} issues e.g. `#80、#79` */
export const issueList = (issues) => issues.map((issue) => `#${issue}`).join('、');

/**
 * @param {string} branch
 * @param {string} value the value of ISSUES_KEY
 * @returns {number[]} the main issue (from the branch name) first
 */
function parseIssues(branch, value) {
  const main = issueOfBranch(branch);
  const listed = value.split(/[\s,]+/).filter((issue) => /^[1-9]\d*$/.test(issue));
  return [...new Set([...(main === undefined ? [] : [main]), ...listed.map(Number)])];
}

/**
 * Every issue a branch works on: the one in its name, then the ones merged into it (#115).
 * @param {string} cwd
 * @param {string} branch
 * @returns {number[]} empty when the name has no issue and nothing is listed
 */
export function issuesOfBranch(cwd, branch) {
  return parseIssues(
    branch,
    git(cwd, ['config', '--get', `branch.${branch}.${ISSUES_KEY}`]).stdout,
  );
}

/**
 * The branch another issue's worktree shares with this issue, when it was merged into one (#115).
 * @param {string} primary
 * @param {string} issue
 * @returns {{ branch: string, main: number, path: string } | undefined}
 */
export function sharedWith(primary, issue) {
  // Git prints the key in lower case but keeps the branch name as it is.
  const lines = git(primary, [
    'config',
    '--get-regexp',
    `^branch\\..*\\.${ISSUES_KEY.toLowerCase()}$`,
  ]);
  for (const line of lines.stdout.split('\n')) {
    const match = /^branch\.(.+)\.aglissues (.*)$/.exec(line);
    const branch = match?.[1] ?? '';
    const main = issueOfBranch(branch);
    if (main === undefined || main === Number(issue)) continue;
    if (parseIssues(branch, match?.[2] ?? '').includes(Number(issue))) {
      return { branch, main, path: findWorktree(primary, String(main)) };
    }
  }
  return undefined;
}

/**
 * Says where a merged issue is worked on and which number the commands take.
 * @param {string} issue
 * @param {{ branch: string, main: number, path: string }} shared
 */
const sharedMessage = (issue, { branch, main, path }) =>
  `Issue #${issue} 已并入 Issue #${main} 的工作树 ${path}（分支 ${branch}），主编号是 ${main}`;

/**
 * @param {string} primary
 * @returns {{ path: string, branch: string | undefined, lock: string | undefined }[]} `lock` is the
 *   reason of a locked worktree, possibly empty
 */
export function listWorktrees(primary) {
  const blocks = mustGit(primary, ['worktree', 'list', '--porcelain']).split(/\n\n+/);
  return blocks.filter(Boolean).map((block) => {
    const path = /^worktree (.+)$/m.exec(block)?.[1] ?? '';
    const branch = /^branch refs\/heads\/(.+)$/m.exec(block)?.[1];
    const lock = /^locked ?(.*)$/m.exec(block)?.[1];
    return { path: resolve(path), branch, lock };
  });
}

/** @param {() => void} fn @returns {number} milliseconds */
function timed(fn) {
  const begin = performance.now();
  fn();
  return Math.round(performance.now() - begin);
}

/**
 * Creates the branch and the worktree for an issue from the latest origin/main.
 * Checks everything first, so a refusal leaves the repository untouched. Installing the
 * dependencies is a separate step (`install`), so that npm ci and uv sync can run side by side.
 * @param {{ cwd: string, issue: string, type: string, slug: string, others?: string[] }} options
 *   `others` are the issues merged into this worktree (#115); they get the same checks
 * @returns {{ path: string, branch: string, timings: { step: string, ms: number }[] }}
 */
export function start({ cwd, issue, type, slug, others = [] }) {
  const branch = branchName(issue, type, slug);
  const issues = [issue, ...others.map(validIssue)];
  if (new Set(issues).size !== issues.length) {
    throw new WorkspaceError(`Issue 编号重复：${issueList(issues)}，没有改动任何东西`);
  }
  const primary = primaryRoot(cwd);
  const path = worktreePath(primary, issue);
  const timings = [];

  // --prune: a branch that was deleted on the remote must not count as "the issue has a branch".
  timings.push({
    step: 'git fetch',
    ms: timed(() => mustGit(primary, ['fetch', '--quiet', '--prune', 'origin'])),
  });
  const branches = localAndRemoteBranches(primary);
  // Links first: where a link is no directory to Git, the ignore rule does not match it either.
  if (leadsElsewhere(primary, join(primary, WORKTREES_DIR))) {
    throw new WorkspaceError(
      `${join(primary, WORKTREES_DIR)} 是链接，会通到别的目录，没有改动任何东西`,
    );
  }
  // Otherwise the primary checkout would show the worktree as an untracked change.
  if (!git(primary, ['check-ignore', '--quiet', `${WORKTREES_DIR}/${issue}`]).ok) {
    throw new WorkspaceError(
      `主目录的 .gitignore 还没有忽略 ${WORKTREES_DIR}/，没有改动任何东西。请先在主目录运行 git pull --ff-only`,
    );
  }
  for (const each of issues) {
    for (const directory of [worktreePath(primary, each), legacyWorktreePath(primary, each)]) {
      if (existsSync(directory)) {
        throw new WorkspaceError(`目录已经存在，没有改动任何东西：${directory}`);
      }
    }
    const taken = branches.find((name) => belongsToIssue(each, name));
    if (taken) {
      throw new WorkspaceError(`Issue #${each} 已经有分支 ${taken}，没有改动任何东西`);
    }
    const shared = sharedWith(primary, each);
    if (shared) throw new WorkspaceError(`${sharedMessage(each, shared)}。没有改动任何东西`);
  }

  // --no-track: the new branch must not get origin/main as its upstream, or a bare `git push`
  // could aim at main.
  timings.push({
    step: 'git worktree add',
    ms: timed(() => {
      mustGit(primary, [
        'worktree',
        'add',
        '--quiet',
        '--no-track',
        '--lock',
        '--reason',
        `${LOCK_PREFIX} issue ${issue}, removed by /done`,
        '-b',
        branch,
        path,
        'origin/main',
      ]);
      if (others.length > 0) {
        const key = `branch.${branch}.${ISSUES_KEY}`;
        const listed = git(primary, ['config', key, issues.join(' ')]);
        if (!listed.ok) {
          throw new WorkspaceError(
            [
              `工作树 ${path} 和分支已创建，但编号清单没有写入，依赖也还没有安装：`,
              listed.stderr,
              `请运行 git config ${key} "${issues.join(' ')}"，再按 /start 技能的“超时的退路”装依赖、指派`,
            ].join('\n'),
          );
        }
      }
      for (const dir of WORK_DIRS) mkdirSync(join(path, '.work', dir), { recursive: true });
    }),
  });
  return { path, branch, timings };
}

/** @param {string} primary */
function localAndRemoteBranches(primary) {
  const refs = mustGit(primary, [
    'for-each-ref',
    '--format=%(refname)',
    'refs/heads',
    'refs/remotes/origin',
  ]);
  return refs.split('\n').map((ref) => ref.replace(/^refs\/(heads|remotes\/origin)\//, ''));
}

/**
 * Runs a fixed command line in a directory and collects its output.
 * @typedef {(command: string, cwd: string) => Promise<{ code: number | null, output: string }>} Runner
 * @type {Runner}
 */
export function runCommand(command, cwd) {
  return new Promise((done) => {
    // npm is a .cmd file on Windows and needs a shell; the command lines are fixed text.
    const child = spawn(command, { cwd, shell: true });
    let output = '';
    child.stdout.on('data', (chunk) => (output += chunk));
    child.stderr.on('data', (chunk) => (output += chunk));
    child.on('error', (error) => done({ code: null, output: output + String(error) }));
    child.on('close', (code) => done({ code, output }));
  });
}

/**
 * Installs the worktree's dependencies: npm ci and, when the worktree has a Python project,
 * uv sync. They do not depend on each other, so they run side by side (#82, 做法 2). Their output
 * would interleave, so it is kept and shown only for the one that failed.
 * @param {string} path the worktree
 * @param {Runner} [run]
 * @returns {Promise<{ step: string, ms: number }[]>}
 */
export async function install(path, run = runCommand) {
  const commands = ['npm ci'];
  if (existsSync(join(path, 'pyproject.toml'))) commands.push('uv sync');
  const results = await Promise.all(
    commands.map(async (command) => {
      const begin = performance.now();
      const result = await run(command, path);
      return { command, ms: Math.round(performance.now() - begin), ...result };
    }),
  );
  const failed = results.filter((result) => result.code !== 0);
  if (failed.length > 0) {
    throw new WorkspaceError(
      failed
        .map((result) =>
          [
            `工作树已创建，但 ${result.command} 失败（退出码 ${result.code}）。请在 ${path} 里重新运行 ${result.command}`,
            tail(result.output),
          ].join('\n'),
        )
        .join('\n\n'),
    );
  }
  return results.map((result) => ({ step: result.command, ms: result.ms }));
}

/** @param {string} text the last lines, enough to see why a command failed */
function tail(text) {
  return text.trim().split(/\r?\n/).slice(-20).join('\n');
}

/**
 * What `start` needs to know from GitHub. The default runs the GitHub CLI; tests pass a fake.
 * @typedef {{
 *   login: () => string,
 *   issue: (issue: string) => {
 *     title: string, state: string, body: string, labels: string[], milestone: string | null,
 *   },
 *   milestones: () => { title: string, number: number, open: number }[],
 *   assign: (issue: string) => void,
 * }} StartGitHub
 */

/**
 * @param {string} cwd
 * @param {string[]} args
 */
function gh(cwd, args) {
  const result = spawnSync('gh', args, { cwd, encoding: 'utf8' });
  if (result.status !== 0) {
    throw new WorkspaceError(`gh ${args.join(' ')} 失败：\n${(result.stderr ?? '').trim()}`);
  }
  return (result.stdout ?? '').trim();
}

/**
 * @param {string} cwd
 * @returns {StartGitHub}
 */
export function githubCli(cwd) {
  return {
    login: () => gh(cwd, ['api', 'user', '--jq', '.login']),
    issue: (issue) => {
      /** @type {{ title: string, state: string, body: string, labels: { name: string }[], milestone: { title: string } | null }} */
      const data = JSON.parse(
        gh(cwd, ['issue', 'view', issue, '--json', 'title,state,body,labels,milestone']),
      );
      return {
        title: data.title,
        state: data.state,
        body: data.body,
        labels: data.labels.map((label) => label.name),
        milestone: data.milestone?.title ?? null,
      };
    },
    milestones: () =>
      JSON.parse(
        gh(cwd, [
          'api',
          'repos/{owner}/{repo}/milestones',
          '--jq',
          '[.[] | {title, number, open: .open_issues}]',
        ]),
      ),
    assign: (issue) => void gh(cwd, ['issue', 'edit', issue, '--add-assignee', '@me']),
  };
}

/** Labels that stop `start` (docs/WORKFLOW.md section 1). */
const STOP_LABELS = ['status:needs-decision', 'status:blocked'];

/**
 * Checks what must hold before an issue is started (#82, 做法 3 and 5), changing nothing: the
 * GitHub account is the one this machine names for Claude (CLAUDE_GH_USER), the issue is open,
 * not waiting for a decision, and in the earliest open milestone.
 * @param {{
 *   issue: string,
 *   github: StartGitHub,
 *   expectedUser: string | undefined,
 *   allowMilestone?: boolean,
 *   allowPending?: boolean,
 * }} options `allowMilestone` and `allowPending` are the user's confirmation after a refusal
 * @returns {{ title: string, milestone: string | null, notes: string[] }}
 */
export function startPreflight({
  issue,
  github,
  expectedUser,
  allowMilestone = false,
  allowPending = false,
}) {
  validIssue(issue);
  if (!expectedUser) {
    throw new WorkspaceError(
      '没有设置环境变量 CLAUDE_GH_USER，无法核对 GitHub 账号，没有改动任何东西',
    );
  }
  const login = github.login();
  if (login !== expectedUser) {
    throw new WorkspaceError(
      `GitHub 账号不一致：当前是 ${login}，CLAUDE_GH_USER 是 ${expectedUser}。没有改动任何东西；账号切换由用户操作`,
    );
  }
  const info = github.issue(issue);
  if (info.state !== 'OPEN') throw new WorkspaceError(`Issue #${issue} 已关闭，没有改动任何东西`);
  const stop = info.labels.filter((label) => STOP_LABELS.includes(label));
  if (stop.length > 0) {
    throw new WorkspaceError(
      `Issue #${issue} 带有 ${stop.join('、')}，先处理再开始；没有改动任何东西`,
    );
  }
  if (!allowPending && pendingDecision(info.body)) {
    throw new WorkspaceError(
      [
        `Issue #${issue} 的“决定”里还有“待决定”，但没有 status:needs-decision 标签。没有改动任何东西。`,
        '先用选项请用户当场决定并写进 Issue；用户坚持先开工时，加 --allow-pending 重新运行。',
      ].join('\n'),
    );
  }
  const notes = [];
  const earliest = github
    .milestones()
    .filter((milestone) => milestone.open > 0)
    .sort((a, b) => a.number - b.number)[0];
  if (info.milestone === null) {
    notes.push('里程碑：无（流程类 Issue 正常；产品类 Issue 要先补上）');
  } else if (earliest && info.milestone !== earliest.title && !allowMilestone) {
    throw new WorkspaceError(
      [
        `Issue #${issue} 属于里程碑“${info.milestone}”，当前最早的未完成里程碑是“${earliest.title}”。没有改动任何东西。`,
        '请用户确认是否先做；确认后加 --allow-milestone 重新运行。',
      ].join('\n'),
    );
  } else {
    notes.push(`里程碑：${info.milestone}`);
  }
  return { title: info.title, milestone: info.milestone, notes };
}

/**
 * Whether the issue's “决定” field still says “待决定”.
 * @param {string} body
 */
export function pendingDecision(body) {
  const decision = /^### 决定\s*$([\s\S]*?)(?=^### |(?![\s\S]))/m.exec(body.replace(/\r\n/g, '\n'));
  return decision ? /待决定/.test(decision[1] ?? '') : false;
}

/**
 * The whole of `start` for the command line: preflight, worktree, dependencies, assignment.
 * @param {{
 *   cwd: string, issue: string, type: string, slug: string,
 *   github?: StartGitHub, expectedUser?: string | undefined, run?: Runner,
 *   allowMilestone?: boolean, allowPending?: boolean, others?: string[],
 * }} options
 */
export async function startIssue({
  cwd,
  issue,
  type,
  slug,
  github = githubCli(cwd),
  expectedUser = process.env.CLAUDE_GH_USER,
  run = runCommand,
  allowMilestone = false,
  allowPending = false,
  others = [],
}) {
  const begin = performance.now();
  branchName(issue, type, slug);
  // Every issue is checked before anything changes, and all refusals are shown together, so the
  // user can answer them at once (#115). The same refusal (the account) is shown only once.
  const checked = [];
  const refusals = new Set();
  for (const each of [issue, ...others]) {
    try {
      const result = startPreflight({
        issue: each,
        github,
        expectedUser,
        allowMilestone,
        allowPending,
      });
      checked.push({ issue: each, ...result });
    } catch (error) {
      if (!(error instanceof WorkspaceError)) throw error;
      refusals.add(error.message);
    }
  }
  const main = checked[0];
  if (refusals.size > 0 || !main) throw new WorkspaceError([...refusals].join('\n\n'));
  emptyTrash(primaryRoot(cwd));
  const created = start({ cwd, issue, type, slug, others });
  const installed = await install(created.path, run);
  const assignMs = timed(() => {
    for (const each of checked) github.assign(each.issue);
  });
  return {
    ...created,
    title: main.title,
    milestone: main.milestone,
    notes: main.notes,
    issues: checked,
    timings: [
      ...created.timings,
      ...installed,
      { step: 'gh issue edit --add-assignee', ms: assignMs },
    ],
    totalMs: Math.round(performance.now() - begin),
  };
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
  const primary = primaryRoot(cwd);
  const expected = findWorktree(primary, issue);
  if (!samePath(top.stdout, expected)) {
    const shared = sharedWith(primary, issue);
    if (shared) {
      return {
        ok: false,
        message: `${sharedMessage(issue, shared)}。请运行 check ${shared.main}`,
      };
    }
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
  const issues = issuesOfBranch(primary, branch);
  return { ok: true, message: `Issue ${issueList(issues)}：${expected}（${branch}）` };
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
 * @typedef {(path: string, options: { recursive: boolean, force?: boolean }) => void} Remove
 * @typedef {(from: string, to: string) => void} Move
 */

/**
 * Removes what is left of a worktree directory.
 *
 * Normally (`all` false) this is the shell `git worktree remove` leaves on Windows: Git reports
 * success but leaves every junction and its parent directories behind, and npm workspaces put
 * junctions into node_modules. The shell is removed only when it holds no files.
 *
 * With `all`, the directory is what a `git worktree remove` that failed half way left behind
 * (#16, 做法 8): Git had already checked that nothing was uncommitted and unregistered the
 * worktree, so every file left is either committed (and in the pull request) or ignored, and all
 * of it goes. A file that cannot be deleted because another process holds it is moved to the
 * recycle folder when it is under `.venv` or `node_modules` (做法 9); anywhere else it is reported.
 *
 * A link is removed as a link, never through to its target, also when `path` itself is one.
 * @param {string} path
 * @param {Remove} [remove] injectable for tests, because a file held open by another process
 *   cannot be simulated on every platform
 * @param {{ all?: boolean, trash?: string, move?: Move, root?: string }} [options] `root` is the
 *   worktree when `path` is only a part of it
 * @returns {{ files: string[], trashed: string[], error?: string }} `files` are the files still
 *   inside; `trashed` the ones moved to the recycle folder; `error` is the system's reason when
 *   the directory could not be read or removed, typically because another process (such as an
 *   open session) uses it as its working directory
 */
export function removeLeftovers(
  path,
  remove = rmSync,
  { all = false, trash, move = renameSync, root = path } = {},
) {
  /** @type {string[]} */
  const trashed = [];
  try {
    if (isLink(path)) unlinkSync(path);
    if (!existsSync(path)) return { files: [], trashed };
    const files = filesUnder(path);
    if (!all && files.length > 0) return { files, trashed };
    try {
      remove(path, RECURSIVE);
      return { files: [], trashed };
    } catch (error) {
      if (!all || !trash) throw error;
      // Delete what can be deleted one file at a time, and move the held files out of the way.
      const stuck = [];
      for (const file of filesUnder(path)) {
        try {
          remove(file, { recursive: false });
        } catch {
          const top = relative(root, file).split(sep)[0] ?? '';
          if (!TRASHABLE.includes(top)) {
            stuck.push(file);
            continue;
          }
          mkdirSync(trash, { recursive: true });
          move(file, join(trash, `${Date.now()}-${trashed.length}-${basename(file)}`));
          trashed.push(file);
        }
      }
      if (stuck.length > 0) {
        return {
          files: stuck,
          trashed,
          error: `${stuck.length} 个文件被占用，它们不在 ${TRASHABLE.join('、')} 里，没有移走`,
        };
      }
      remove(path, RECURSIVE);
      return { files: [], trashed };
    }
  } catch (error) {
    // The worktree is already gone from Git; the caller must still delete the branch and sync.
    return { files: [], trashed, error: error instanceof Error ? error.message : String(error) };
  }
}

/**
 * Empties the recycle folder of the files no process holds any more (#16, 做法 9). Held files
 * stay for the next time; nothing else is touched.
 * @param {string} primary
 * @param {Remove} [remove]
 * @returns {{ removed: number, kept: number }}
 */
export function emptyTrash(primary, remove = rmSync) {
  const trash = trashPath(primary);
  if (!existsSync(trash)) return { removed: 0, kept: 0 };
  let removed = 0;
  let kept = 0;
  for (const name of readdirSync(trash)) {
    try {
      remove(join(trash, name), { recursive: true, force: true });
      removed += 1;
    } catch {
      kept += 1;
    }
  }
  if (kept === 0) {
    try {
      remove(trash, { recursive: true, force: true });
    } catch {
      // Another start or done may be filling it right now; it is emptied next time.
    }
  }
  return { removed, kept };
}

/**
 * Removes a worktree with `git worktree remove`, retrying a few times: a session that was just
 * archived may still be exiting and holding the directory (#16, 做法 10).
 * @typedef {(primary: string, path: string) => { ok: boolean, stderr: string }} RemoveWorktree
 * @type {RemoveWorktree}
 */
export const gitWorktreeRemove = (primary, path) => git(primary, ['worktree', 'remove', path]);

/** @param {number} ms */
export function sleep(ms) {
  if (ms > 0) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

/**
 * The state of an issue's worktree and branch as `done` sees it, read without changing anything.
 * @param {string} primary
 * @param {string} issue
 */
function locate(primary, issue) {
  const path = findWorktree(primary, issue);
  const worktree = listWorktrees(primary).find((entry) => samePath(entry.path, path));
  if (worktree) {
    return { path, registered: true, branch: worktree.branch, lock: worktree.lock ?? null };
  }
  // Not registered any more: a `git worktree remove` that failed half way (#16, 做法 8) leaves the
  // branch, and often the directory too.
  const branches = mustGit(primary, ['for-each-ref', '--format=%(refname:short)', 'refs/heads'])
    .split('\n')
    .filter((name) => name && belongsToIssue(issue, name));
  if (branches.length > 1) {
    throw new WorkspaceError(
      `Issue #${issue} 没有登记的工作树，却有 ${branches.length} 个本地分支（${branches.join('、')}），判断不了该删哪个，没有删除任何东西`,
    );
  }
  return { path, registered: false, branch: branches[0], lock: null };
}

/**
 * Whether a directory holds no file at all. One that cannot be read counts as not empty.
 * @param {string} path
 */
function isEmptyShell(path) {
  try {
    return filesUnder(path).length === 0;
  } catch {
    return false;
  }
}

/**
 * @param {string} primary
 * @param {string} branch
 */
const doneStarted = (primary, branch) =>
  git(primary, ['config', '--get', `branch.${branch}.${DONE_KEY}`]).ok;

/**
 * Git's own folder of a worktree, .git/worktrees/<name>, found by the path it points at: the name
 * is usually, but not always, the worktree's directory name.
 * @param {string} primary
 * @param {string} path
 * @returns {string | undefined}
 */
function adminDir(primary, path) {
  const all = join(primary, '.git', 'worktrees');
  if (!existsSync(all)) return undefined;
  return readdirSync(all)
    .map((name) => join(all, name))
    .find((dir) => {
      const link = join(dir, 'gitdir');
      return (
        existsSync(link) && samePath(dirname(resolve(dir, readFileSync(link, 'utf8').trim())), path)
      );
    });
}

/** What `residue` looks at, in the words of the report. */
export const RESIDUE_ITEMS = [
  '目录',
  '本地分支',
  'git worktree list',
  '.git/worktrees 里的登记和锁',
  '回收目录',
];

/**
 * Looks again at everything `done` should have removed (#156), whatever the commands reported.
 * @param {string} primary
 * @param {{ path: string, branch: string | null, admin: string | undefined }} worktree `admin` is
 *   Git's folder of the worktree as it was before
 * @returns {string[]} what is left and what to do about it; empty when all is clean
 */
export function residue(primary, { path, branch, admin }) {
  const left = [];
  if (existsSync(path) || isLink(path)) {
    left.push(`目录 ${path}：关闭正在使用它的会话和程序后，重新运行 done`);
  }
  if (branch && git(primary, ['rev-parse', '--verify', '--quiet', `refs/heads/${branch}`]).ok) {
    left.push(`本地分支 ${branch}：重新运行 done`);
  }
  if (listWorktrees(primary).some((entry) => samePath(entry.path, path))) {
    left.push(`git worktree list 里还有 ${path}：重新运行 done`);
  }
  const registration = admin && existsSync(admin) ? admin : adminDir(primary, path);
  if (registration) {
    left.push(`登记（和锁）${registration}：确认 ${path} 已经不在后，运行 git worktree prune`);
  }
  const trash = trashPath(primary);
  if (existsSync(trash)) {
    left.push(
      `回收目录 ${trash} 里有 ${readdirSync(trash).length} 项还被占用：不影响使用，占用的程序关闭后，下次 start 或 done 会清空`,
    );
  }
  return left;
}

/**
 * The checks `done` makes before it deletes anything, shared by `--dry-run` and the real run.
 * Refusals are collected, not thrown, so a dry run can show all of them at once.
 * @param {{
 *   cwd: string,
 *   issue: string,
 *   mergedPrs?: (primary: string, branch: string) => { number: number, headSha: string }[],
 * }} options
 */
export function preflight({ cwd, issue, mergedPrs = findMergedPrs }) {
  validIssue(issue);
  const primary = primaryRoot(cwd);
  const { path, registered, branch, lock } = locate(primary, issue);
  const directory = existsSync(path);
  /** @type {string[]} */
  const problems = [];
  const report = {
    issue: Number(issue),
    primary,
    path,
    registered,
    directory,
    branch: branch ?? null,
    /** @type {number | null} */
    pr: null,
    /** @type {string | null} */
    headSha: null,
    behind: 0,
    /** @type {number | null} */
    uncommitted: null,
    commitsInPr: false,
    problems,
    /** Only the empty directory of a worktree that is already gone is left (#119). */
    emptyShell: false,
    /** The reason of the worktree's lock, null when it is not locked (#156). */
    lock,
    /** An earlier run passed the checks and stopped after that (#156). */
    started: branch !== undefined && doneStarted(primary, branch),
    /** That run had already begun to delete the worktree's own files (#156). */
    partial: false,
  };
  // Nothing that could delete the wrong files goes further, whatever else is wrong.
  const other = [worktreePath(primary, issue), legacyWorktreePath(primary, issue)].find(
    (place) => !samePath(place, path) && existsSync(place),
  );
  if (other) {
    problems.push(`Issue #${issue} 有两个目录：${path} 和 ${other}，判断不了该删哪个，请用户确认`);
    return report;
  }
  const base = samePath(path, worktreePath(primary, issue)) ? primary : dirname(primary);
  if (leadsElsewhere(base, path)) {
    problems.push(`${path} 是链接，或者经过链接，会通到别的目录，没有删除任何东西`);
    return report;
  }
  if (lock !== null && !lock.startsWith(LOCK_PREFIX)) {
    problems.push(
      `工作树 ${path} 被上锁，不是 start 加的锁（原因：${lock || '没有写'}），没有解锁也没有删除。请用户确认后运行 git worktree unlock`,
    );
  }
  const shared = !registered && !branch ? sharedWith(primary, issue) : undefined;
  if (shared) {
    problems.push(`${sharedMessage(issue, shared)}。请运行 done ${shared.main}`);
    return report;
  }
  if (!registered && !branch && directory && isEmptyShell(path)) {
    // An earlier run removed the worktree and the branch, but a session still held the directory
    // (#119). Nothing in it can be lost, so there is no pull request to ask about.
    if (isInside(path, cwd)) {
      problems.push(`不能在要删除的工作树里运行。请先进入主目录：${primary}`);
    }
    return { ...report, emptyShell: true };
  }
  if (!registered && !branch) {
    problems.push(
      directory
        ? `没有找到 Issue #${issue} 的工作树和分支，只剩目录：${path}。无法确认里面的东西都已合并，请用户确认后手动删除`
        : `没有找到 Issue #${issue} 的工作树：${path}`,
    );
    return report;
  }
  if (isInside(path, cwd)) {
    problems.push(`不能在要删除的工作树里运行。请先进入主目录：${primary}`);
  }
  if (!branch || !belongsToIssue(issue, branch)) {
    problems.push(
      `工作树 ${path} 不在 Issue #${issue} 的分支上，实际是：${branch ?? '（游离的 HEAD）'}`,
    );
    return report;
  }
  // After Git unregistered the worktree there is nothing to ask: `git worktree remove` checked for
  // changes before it started deleting. A registered one whose directory is gone has none either.
  if (registered && directory) {
    const top = git(path, ['rev-parse', '--show-toplevel']);
    const intact = top.ok && samePath(top.stdout, path);
    if (!intact && !report.started) {
      problems.push(
        `工作树 ${path} 的 .git 文件不在了，不知道为什么，没有删除任何东西。请用户确认`,
      );
    } else {
      // Without its .git file, plain Git run here would answer for the primary checkout around it.
      const admin = intact ? undefined : adminDir(primary, path);
      const where = intact ? [] : [`--git-dir=${admin}`, `--work-tree=${path}`];
      const changes = mustGit(path, [...where, 'status', '--porcelain']);
      const lines = changes ? changes.split('\n') : [];
      report.uncommitted = lines.length;
      // Files missing after a stopped run were deleted by it; they are in the branch's commits.
      if (report.started && lines.every((line) => /^ ?D /.test(line))) {
        report.partial = !intact || lines.length > 0;
      } else if (changes) {
        problems.push(`工作树里还有 ${report.uncommitted} 个未提交的改动，没有删除：${path}`);
      }
    }
  }
  const merged = mergedPrs(primary, branch);
  if (merged.length === 0) {
    problems.push(`分支 ${branch} 还没有已合并的 PR，没有删除任何东西`);
    return report;
  }
  const tip = mustGit(primary, ['rev-parse', `refs/heads/${branch}`]);
  try {
    const { pr, behind } = containingPr(primary, branch, tip, merged);
    Object.assign(report, { pr: pr.number, headSha: pr.headSha, behind, commitsInPr: true });
  } catch (error) {
    if (!(error instanceof WorkspaceError)) throw error;
    report.pr = merged[0]?.number ?? null;
    problems.push(error.message);
  }
  return report;
}

/**
 * After the pull request is merged: removes the issue's worktree and local branch, fast-forwards
 * the primary checkout and looks whether anything is left. Refuses, before it unlocks or deletes
 * anything, whenever work could be lost. Running it again after it stopped half way finishes the
 * job (#16, 做法 8; #156).
 *
 * The dependencies go first and through Node: Git cannot delete a hard link of a `.pyd` that some
 * other Python process has loaded, and would give up half way.
 * @param {{
 *   cwd: string,
 *   issue: string,
 *   mergedPrs?: (primary: string, branch: string) => { number: number, headSha: string }[],
 *   removeWorktree?: RemoveWorktree,
 *   remove?: Remove,
 *   move?: Move,
 *   attempts?: number,
 *   delayMs?: number,
 * }} options
 * @returns {{
 *   path: string,
 *   branch: string | null,
 *   pr: number | null,
 *   headSha: string | null,
 *   behind: number,
 *   primary: string,
 *   synced: boolean,
 *   resumed: boolean,
 *   before: string,
 *   after: string,
 *   leftover: string[],
 *   trashed: string[],
 *   removeError?: string | undefined,
 *   residue: string[],
 * }} `headSha` is the pull request's head when it was merged; `behind` counts the commits on its
 *   first-parent line that the local branch never pulled (typically the merge commit of
 *   "Update branch"), normally 0. `resumed` says an earlier run had already started.
 *   `before` and `after` are the primary checkout's commit around the fast-forward.
 *   `leftover` lists files that are still in the worktree directory; normally it is empty.
 *   `trashed` lists the held files moved to the recycle folder.
 *   `removeError` is why the directory itself could not be removed (e.g. in use by a process).
 *   `residue` is what the final look found (see `residue`); normally it is empty.
 *   `branch`, `pr` and `headSha` are null when only an empty directory was left (#119)
 */
export function done({
  cwd,
  issue,
  mergedPrs = findMergedPrs,
  removeWorktree = gitWorktreeRemove,
  remove = rmSync,
  move = renameSync,
  attempts = 3,
  delayMs = 1000,
}) {
  const report = preflight({ cwd, issue, mergedPrs });
  if (report.problems.length > 0) throw new WorkspaceError(report.problems.join('\n'));
  const { primary, path, branch } = report;
  const admin = adminDir(primary, path);
  /** @param {string | null} gone the deleted branch */
  const finalLook = (gone) => {
    emptyTrash(primary, remove);
    return residue(primary, { path, branch: gone, admin });
  };
  if (report.emptyShell) {
    // Not `all`: a file that appeared since the check stops the removal and is reported.
    const { files, trashed, error } = removeLeftovers(path, remove);
    return {
      path,
      branch: null,
      pr: null,
      headSha: null,
      behind: 0,
      primary,
      ...syncPrimary(primary),
      resumed: true,
      leftover: files,
      trashed,
      removeError: error,
      residue: finalLook(null),
    };
  }
  if (!branch || report.pr === null || report.headSha === null) {
    throw new WorkspaceError(`内部错误：预检查通过，却缺少分支或 PR（Issue #${issue}）`);
  }

  // From here on things change. The mark comes first: every later stop leaves it behind.
  mustGit(primary, ['config', `branch.${branch}.${DONE_KEY}`, 'true']);
  // A stop leaves the worktree unlocked. That is safe: all its commits are in the pull request.
  if (report.lock !== null) mustGit(primary, ['worktree', 'unlock', path]);

  const trash = trashPath(primary);
  /** @type {string[]} */
  const trashed = [];
  const isRegistered = () => listWorktrees(primary).some((entry) => samePath(entry.path, path));
  /** Whether Git no longer looks after the directory, so everything left in it goes. */
  let abandoned = !report.registered;
  if (report.registered) {
    // All of these are ignored by Git. After a stopped run the rest of the directory goes the same
    // way, because `git worktree remove` refuses a worktree with missing files.
    const targets = report.partial ? [path] : TRASHABLE.map((name) => join(path, name));
    for (const target of targets) {
      const cleared = removeLeftovers(target, remove, { all: true, trash, move, root: path });
      trashed.push(...cleared.trashed);
      if (existsSync(target)) {
        throw new WorkspaceError(
          [
            `没有删干净：${target}`,
            ...(cleared.error ? [`系统给出的原因：${cleared.error}`] : []),
            ...cleared.files.slice(0, 10).map((file) => `  ${file}`),
            '分支和工作树的登记都还在。请关闭正在使用它的会话和程序后，重新运行 done，会接着做完。',
          ].join('\n'),
        );
      }
    }
    let removed = removeWorktree(primary, path);
    for (let attempt = 1; !removed.ok && attempt < attempts; attempt += 1) {
      if (!isRegistered()) break;
      sleep(delayMs);
      removed = removeWorktree(primary, path);
    }
    if (!removed.ok) {
      if (isRegistered()) {
        throw new WorkspaceError(
          [
            `删除工作树失败，分支和工作树的登记都还在：${path}`,
            removed.stderr,
            '请先归档以这个目录为工作目录的 Claude 会话，并关闭正在使用它的程序（工作台、终端、编辑器）后，重新运行 done。',
          ].join('\n'),
        );
      }
      // Git gave up half way but already unregistered the worktree: finish the job.
      abandoned = true;
    }
  }
  const rest = removeLeftovers(path, remove, { all: abandoned, trash, move });
  trashed.push(...rest.trashed);
  if (abandoned && existsSync(path) && !isEmptyShell(path)) {
    // Without the branch, the next run could not tell whose files these are, and would refuse.
    throw new WorkspaceError(
      [
        leftoverReport({
          path,
          leftover: rest.files,
          removeError: rest.error ?? '目录里还有文件',
        }),
        `分支 ${branch} 还保留着，重新运行 done 会接着做完。`,
      ].join('\n'),
    );
  }
  mustGit(primary, ['branch', '-D', branch]);

  return {
    path,
    branch,
    pr: report.pr,
    headSha: report.headSha,
    behind: report.behind,
    primary,
    ...syncPrimary(primary),
    resumed: report.started || !report.registered,
    leftover: rest.files,
    trashed,
    removeError: rest.error,
    residue: finalLook(branch),
  };
}

/**
 * Brings the primary checkout up to date, but only in its normal state: on main and clean. Being
 * offline is no error here: the worktree is already gone, and a rerun could not find it.
 * @param {string} primary
 */
function syncPrimary(primary) {
  const before = mustGit(primary, ['rev-parse', 'HEAD']);
  const fetched = git(primary, ['fetch', '--quiet', '--prune', 'origin']).ok;
  const onMain = git(primary, ['symbolic-ref', '--quiet', '--short', 'HEAD']).stdout === 'main';
  const clean = mustGit(primary, ['status', '--porcelain']) === '';
  const synced =
    fetched && onMain && clean && git(primary, ['merge', '--quiet', '--ff-only', 'origin/main']).ok;
  return { synced, before, after: mustGit(primary, ['rev-parse', 'HEAD']) };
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
 * The files of the workflow tooling that changed between two commits of the primary checkout
 * (#16, 做法 5): a session started before them still runs the old skills, hooks and scripts.
 * @param {string} primary
 * @param {string} from
 * @param {string} to
 * @returns {string[]}
 */
export function toolingChanges(primary, from, to) {
  if (from === to) return [];
  return mustGit(primary, ['diff', '--name-only', from, to, '--', ...TOOLING_DIRS])
    .split('\n')
    .filter(Boolean);
}

/**
 * @param {string[]} files
 * @returns {string | null}
 */
export function toolingReport(files) {
  if (files.length === 0) return null;
  const shown = files.slice(0, 10).map((file) => `  ${file}`);
  return [
    `这次合并改了流程工具（${files.length} 个文件），建议新开一个调度会话：当前会话用的还是旧的技能和钩子。`,
    ...shown,
    ...(files.length > shown.length ? ['  ……'] : []),
  ].join('\n');
}

/**
 * Splits the `### 后续` subsection of a PR body by who does each item (#16, 做法 6). Items are the
 * top-level list items; an item without a tag is kept apart so `/done` can ask about it.
 * @param {string} body
 */
export function followUps(body) {
  const risks = parseSections(body).get('风险与后续') ?? '';
  const subsections = parseSubsections(risks);
  const text = subsections.get('后续') ?? risks;
  /** @type {{ claude: string[], user: string[], issue: string[], untagged: string[], text: string, decisions: string | null }} */
  const result = {
    claude: [],
    user: [],
    issue: [],
    untagged: [],
    text,
    decisions: subsections.get('决定记录') ?? null,
  };
  for (const item of text.split('\n').filter((line) => /^[-*] /.test(line))) {
    const entry = item.replace(/^[-*] (\[[ xX]\] )?/, '');
    const tag = /^\[(Claude|用户|另开 Issue)\]\s*/.exec(entry);
    const rest = tag ? entry.slice(tag[0].length) : entry;
    if (tag?.[1] === 'Claude') result.claude.push(rest);
    else if (tag?.[1] === '用户') result.user.push(rest);
    else if (tag?.[1] === '另开 Issue') result.issue.push(rest);
    else result.untagged.push(rest);
  }
  return result;
}

/**
 * A process that may hold a worktree: its program or its command line names the worktree.
 * @typedef {{ pid: number, parent?: number, name: string, executable: string | null, commandLine: string | null }} ProcessInfo
 */

/**
 * Lists the processes on Windows without administrator rights (Win32_Process). A process whose
 * only tie to the worktree is its current directory cannot be seen this way (#16, 做法 7).
 * @returns {ProcessInfo[]}
 */
export function listProcesses() {
  if (process.platform !== 'win32') return [];
  const result = spawnSync(
    'powershell',
    [
      '-NoProfile',
      '-Command',
      'Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,ExecutablePath,CommandLine | ConvertTo-Json -Compress',
    ],
    { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 },
  );
  if (result.status !== 0) return [];
  /** @type {{ ProcessId: number, ParentProcessId: number, Name: string, ExecutablePath: string | null, CommandLine: string | null }[]} */
  const raw = JSON.parse(result.stdout || '[]');
  return raw.map((entry) => ({
    pid: entry.ProcessId,
    parent: entry.ParentProcessId,
    name: entry.Name,
    executable: entry.ExecutablePath,
    commandLine: entry.CommandLine,
  }));
}

/**
 * The processes whose program or command line lies in the worktree. `albion-gather-lab-1` does not
 * match `albion-gather-lab-16`: the path must end there or go on with a separator. This process
 * and its ancestors (the shells that started it) are never holders: their command lines may name
 * the worktree only because they run this check.
 * @param {string} path
 * @param {ProcessInfo[]} processes
 * @param {number} [self] this process
 */
export function holdersOf(path, processes, self = process.pid) {
  const parents = new Map(processes.map((entry) => [entry.pid, entry.parent]));
  const own = new Set();
  for (let pid = /** @type {number | undefined} */ (self); pid !== undefined && !own.has(pid);) {
    own.add(pid);
    pid = parents.get(pid);
  }
  const normalize = (/** @type {string} */ text) =>
    process.platform === 'win32' ? text.replace(/\//g, '\\').toLowerCase() : text;
  const target = normalize(resolve(path));
  const escaped = target.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const pattern = new RegExp(`${escaped}(?=[\\\\/"'\\s]|$)`);
  return processes.filter(
    (entry) =>
      !own.has(entry.pid) &&
      [entry.executable, entry.commandLine].some((text) => text && pattern.test(normalize(text))),
  );
}

/**
 * What `done --dry-run` reads from GitHub besides the merged pull requests.
 * @typedef {{
 *   issue: (issue: string) => { state: string, title: string, milestone: string | null },
 *   milestoneOpen: (title: string) => number | null,
 *   pr: (pr: number) => { body: string, comments: string[], closes?: number[] },
 * }} DoneGitHub
 */

/**
 * The issues of the pull request's own repository: a number of another one means nothing here.
 * @param {string} prUrl
 * @param {{ number: number, url: string }[]} references
 */
export function ownIssues(prUrl, references) {
  const base = prUrl.replace(/\/pull\/\d+$/, '/issues/');
  return references.filter(({ url }) => url.startsWith(base)).map(({ number }) => number);
}

/**
 * @param {string} cwd
 * @returns {DoneGitHub}
 */
export function doneGithubCli(cwd) {
  return {
    issue: (issue) => {
      /** @type {{ state: string, title: string, milestone: { title: string } | null }} */
      const data = JSON.parse(gh(cwd, ['issue', 'view', issue, '--json', 'state,title,milestone']));
      return { state: data.state, title: data.title, milestone: data.milestone?.title ?? null };
    },
    milestoneOpen: (title) => {
      /** @type {{ title: string, open_issues: number }[]} */
      const all = JSON.parse(
        gh(cwd, [
          'api',
          'repos/{owner}/{repo}/milestones?state=all',
          '--jq',
          '[.[] | {title, open_issues}]',
        ]),
      );
      return all.find((milestone) => milestone.title === title)?.open_issues ?? null;
    },
    pr: (pr) => {
      /** @type {{ body: string, comments: { body: string }[], url: string, closingIssuesReferences: { number: number, url: string }[] }} */
      const data = JSON.parse(
        gh(cwd, ['pr', 'view', String(pr), '--json', 'body,comments,url,closingIssuesReferences']),
      );
      return {
        body: data.body,
        comments: data.comments.map((comment) => comment.body),
        closes: ownIssues(data.url, data.closingIssuesReferences),
      };
    },
  };
}

/**
 * `done --dry-run` (#16, 做法 1): the preflight plus what the skill needs to finish in one go,
 * changing nothing: the issue and its milestone, the PR's follow-ups and decision record, the
 * comment of an earlier `/done` run, and the processes that hold the worktree. When the pull
 * request or the branch covers more than one issue, `issues` lists the state of each (#115);
 * `linked` is false for one the pull request does not close: a hint for the report, not a
 * refusal, because the code is merged and an issue may have been split off on purpose.
 * @param {{
 *   cwd: string,
 *   issue: string,
 *   mergedPrs?: (primary: string, branch: string) => { number: number, headSha: string }[],
 *   github?: DoneGitHub,
 *   processes?: () => ProcessInfo[],
 * }} options
 */
export function dryRun({
  cwd,
  issue,
  mergedPrs = findMergedPrs,
  github,
  processes = listProcesses,
}) {
  const report = preflight({ cwd, issue, mergedPrs });
  const hub = github ?? doneGithubCli(report.primary);
  const info = hub.issue(issue);
  const pr = report.pr === null ? null : hub.pr(report.pr);
  const listed = report.branch ? issuesOfBranch(report.primary, report.branch) : [];
  const all = [...new Set([Number(issue), ...listed, ...(pr?.closes ?? [])])];
  const issues = all.map((number) => {
    const each = number === Number(issue) ? info : hub.issue(String(number));
    return {
      issue: number,
      state: each.state,
      title: each.title,
      milestone: each.milestone,
      milestoneOpen: each.milestone === null ? null : hub.milestoneOpen(each.milestone),
      linked: pr?.closes?.includes(number) ?? null,
    };
  });
  const previous = pr?.comments.filter((comment) => comment.includes(DONE_MARKER)).at(-1) ?? null;
  return {
    ok: report.problems.length === 0,
    ...report,
    issueState: info.state,
    title: info.title,
    milestone: info.milestone,
    milestoneOpen: issues[0]?.milestoneOpen ?? null,
    ...(issues.length > 1 ? { issues } : {}),
    followUps: pr ? followUps(pr.body) : null,
    doneComment: previous,
    holders: report.directory ? holdersOf(report.path, processes()) : [],
  };
}

/**
 * Builds the note for a branch that `done` removed while it was behind its pull request's head.
 * @param {{ pr: number | null, headSha: string | null, behind: number }} result
 * @returns {string | null} null when the branch was at the head
 */
export function behindReport({ pr, headSha, behind }) {
  if (behind === 0 || pr === null || headSha === null) return null;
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
      ...leftover.slice(0, 10).map((file) => `  ${file}`),
      '目录很可能被占用：先归档（或关闭）以这个目录为工作目录的 Claude 会话，再关闭在里面运行的终端和程序，',
      '然后重新运行 done（分支已删除时，确认后手动删除这个目录）。',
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

/** @param {number} ms */
const seconds = (ms) => `${(ms / 1000).toFixed(1)} 秒`;

const USAGE = `Usage:
  node scripts/workspace.mjs start <issue> <type> <slug> [--with <issue>[,<issue>...]] [--allow-milestone] [--allow-pending]
  node scripts/workspace.mjs check <issue>
  node scripts/workspace.mjs done <issue>... [--dry-run] [--since <commit>]`;

/**
 * @param {string[]} argv
 * @returns {{ positional: string[], flags: Set<string>, since: string | undefined, others: string[] | undefined }}
 */
export function parseArgs(argv) {
  const positional = [];
  const flags = new Set();
  let since;
  /** @type {string[] | undefined} */
  let others;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i] ?? '';
    // An empty value is kept, so mainDone can refuse it instead of silently comparing from HEAD.
    if (arg === '--since') since = argv[++i] ?? '';
    else if (arg === '--with' || arg.startsWith('--with=')) {
      // PowerShell splits an unquoted `79,81` into two arguments, so all numbers that follow count.
      const values = arg === '--with' ? [] : [arg.slice('--with='.length)];
      while (/^[\d,]+$/.test(argv[i + 1] ?? '')) values.push(argv[++i] ?? '');
      others = [...(others ?? []), ...values.flatMap((value) => value.split(',')).filter(Boolean)];
    } else if (arg.startsWith('--')) flags.add(arg);
    else positional.push(arg);
  }
  return { positional, flags, since, others };
}

/**
 * @param {string} cwd
 * @param {string[]} issues
 * @param {Set<string>} flags
 * @param {string | undefined} since
 */
function mainDone(cwd, issues, flags, since) {
  if (since !== undefined) {
    // Checked before anything is deleted: a missing value (a shell variable that was lost between
    // two commands) or a wrong one would otherwise hide the tooling report or fail at the end.
    if (!since || since.startsWith('--')) {
      throw new WorkspaceError(
        '--since 后面要写提交号（git pull 之前的 git rev-parse HEAD），实际是空的；没有删除任何东西',
      );
    }
    if (!git(primaryRoot(cwd), ['rev-parse', '--verify', '--quiet', `${since}^{commit}`]).ok) {
      throw new WorkspaceError(`--since 的值不是这个仓库里的提交：${since}；没有删除任何东西`);
    }
  }
  if (flags.has('--dry-run')) {
    const reports = issues.map((issue) => {
      try {
        return dryRun({ cwd, issue });
      } catch (error) {
        if (!(error instanceof WorkspaceError)) throw error;
        return { ok: false, issue: Number(issue), problems: [error.message] };
      }
    });
    console.log(JSON.stringify(reports, null, 2));
    process.exitCode = reports.every((report) => report.ok) ? 0 : 1;
    return;
  }
  const primary = primaryRoot(cwd);
  const trash = emptyTrash(primary);
  if (trash.kept > 0)
    console.log(`回收目录里还有 ${trash.kept} 项被占用，下次再清：${trashPath(primary)}`);
  const first = since ?? mustGit(primary, ['rev-parse', 'HEAD']);
  let failed = false;
  for (const issue of issues) {
    try {
      const result = done({ cwd, issue });
      const report = leftoverReport(result);
      if (result.pr === null) {
        if (!report) console.log(`Issue #${issue}：已删除只剩空文件夹的目录 ${result.path}`);
      } else {
        console.log(
          `Issue #${issue}：PR #${result.pr} 已合并：已删除工作树 ${result.path} 和分支 ${result.branch}${result.resumed ? '（接着上一次没做完的收尾）' : ''}`,
        );
      }
      if (result.trashed.length > 0) {
        console.log(
          `  有 ${result.trashed.length} 个被占用的文件移到了回收目录 ${trashPath(primary)}`,
        );
      }
      const behind = behindReport(result);
      if (behind) console.log(behind);
      console.log(
        result.synced
          ? `主目录已同步到最新的 main：${result.primary}`
          : `主目录没有同步（不在 main 上、有未提交的改动、取不到远端的最新提交，或无法快进）：${result.primary}`,
      );
      if (report) console.error(report);
      if (result.residue.length === 0) {
        console.log(`收尾核对，没有残留：${RESIDUE_ITEMS.join('、')}`);
      } else {
        console.error(
          ['收尾核对，还有残留：', ...result.residue.map((item) => `  ${item}`)].join('\n'),
        );
      }
      if (report || result.residue.length > 0) failed = true;
    } catch (error) {
      if (!(error instanceof WorkspaceError)) throw error;
      console.error(`Issue #${issue}：${error.message}`);
      failed = true;
    }
  }
  const tooling = toolingReport(
    toolingChanges(primary, first, mustGit(primary, ['rev-parse', 'HEAD'])),
  );
  if (tooling) console.log(tooling);
  process.exitCode = failed ? 1 : 0;
}

/**
 * @param {string} cwd
 * @param {string[]} args
 * @param {Set<string>} flags
 * @param {string[] | undefined} others
 */
async function mainStart(cwd, [issue = '', type = '', slug = ''], flags, others) {
  if (others?.length === 0) {
    throw new WorkspaceError('--with 后面要写 Issue 编号，例如 --with 79,81；没有改动任何东西');
  }
  const result = await startIssue({
    cwd,
    issue,
    type,
    slug,
    others: others ?? [],
    allowMilestone: flags.has('--allow-milestone'),
    allowPending: flags.has('--allow-pending'),
  });
  for (const each of result.issues) {
    console.log(`Issue #${each.issue}：${each.title}`);
    for (const note of each.notes) console.log(note);
  }
  if (result.issues.length > 1) {
    console.log(
      `共用一个工作树和一个 PR：${issueList(result.issues.map((each) => each.issue))}，主编号是 ${issue}`,
    );
  }
  console.log(`已创建工作树并上锁：${result.path}（分支 ${result.branch}），已指派给自己`);
  console.log('耗时：');
  for (const { step, ms } of result.timings) console.log(`  ${step}：${seconds(ms)}`);
  console.log(`  合计：${seconds(result.totalMs)}（npm ci 和 uv sync 同时运行）`);
  console.log('之后的编辑、提交、验证和验收都在这个目录里进行。');
}

async function main() {
  const [command, ...rest] = process.argv.slice(2);
  const { positional, flags, since, others } = parseArgs(rest);
  const cwd = process.cwd();
  try {
    if (command === 'start' && positional.length === 3) {
      await mainStart(cwd, positional, flags, others);
    } else if (command === 'check' && positional.length === 1) {
      const result = check({ cwd, issue: positional[0] ?? '' });
      (result.ok ? console.log : console.error)(result.message);
      process.exitCode = result.ok ? 0 : 1;
    } else if (command === 'done' && positional.length > 0) {
      mainDone(cwd, positional, flags, since);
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
  await main();
}
