// @ts-check
// Claude Code hooks for this repository (Wakarito ADR 0016, adopted by ADR 0003, layer 4), wired up in .claude/settings.json.
//
//   node scripts/claude-hooks.mjs pre-command     PreToolUse for Bash and PowerShell
//   node scripts/claude-hooks.mjs pre-edit        PreToolUse for Edit, Write and NotebookEdit
//   node scripts/claude-hooks.mjs session-start   SessionStart: describes the workspace
//
// The hooks refuse, before anything runs, what the workflow forbids: editing or changing branches
// in the primary checkout, pushing to main, merging pull requests and switching GitHub accounts.
// They read the command text, which cannot see through every way of writing a command, so they are
// an early, explanatory check. The Git hooks in .githooks remain the real barrier.
//
// A hook that breaks must not stop all work: every unexpected error ends in "no decision".
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, isAbsolute, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { issueList, issueOfBranch, issuesOfBranch, listWorktrees } from './workspace.mjs';

/**
 * Where a directory is, relative to this repository.
 * @typedef {'primary' | 'worktree' | 'elsewhere'} Place
 */

/**
 * @param {string} cwd
 * @param {string[]} args
 */
function git(cwd, args) {
  const result = spawnSync('git', args, { cwd, encoding: 'utf8' });
  return { ok: result.status === 0, stdout: (result.stdout ?? '').trim() };
}

/** @param {string} path */
function canonical(path) {
  const full = resolve(path);
  return process.platform === 'win32' ? full.toLowerCase() : full;
}

/** @param {string} dir */
function nearestExisting(dir) {
  let current = resolve(dir);
  while (!existsSync(current) && dirname(current) !== current) current = dirname(current);
  return current;
}

/**
 * The directory that holds this repository's shared `.git` folder, found from this script.
 * @returns {string | undefined}
 */
function ownCommonDir() {
  if (ownCommonDirCache === null) {
    const here = dirname(fileURLToPath(import.meta.url));
    const result = git(here, ['rev-parse', '--path-format=absolute', '--git-common-dir']);
    ownCommonDirCache = result.ok ? canonical(result.stdout) : undefined;
  }
  return ownCommonDirCache;
}
/** @type {string | undefined | null} null until first asked; it cannot change within one run */
let ownCommonDirCache = null;

/**
 * @param {string} dir a directory, which may not exist yet
 * @returns {Place} `primary` and `worktree` only for checkouts of this repository
 */
export function placeOf(dir) {
  const result = git(nearestExisting(dir), [
    'rev-parse',
    '--path-format=absolute',
    '--git-dir',
    '--git-common-dir',
  ]);
  if (!result.ok) return 'elsewhere';
  const [gitDir, commonDir] = result.stdout.split('\n').map(canonical);
  if (!commonDir || commonDir !== ownCommonDir()) return 'elsewhere';
  return gitDir === commonDir ? 'primary' : 'worktree';
}

/**
 * Removes text that is data, not commands: shell here-documents and PowerShell here-strings.
 * @param {string} text
 */
function stripHereText(text) {
  return text
    .replace(/<<-?\s*(['"]?)([A-Za-z_]\w*)\1[^\n]*\n[\s\S]*?\n[ \t]*\2[ \t]*(?=\n|$)/g, '')
    .replace(/@(['"])\r?\n[\s\S]*?\r?\n\1@/g, '""');
}

/**
 * Splits a command line into statements (at `&&`, `||`, `;`, `|`, `&` and line breaks) and each
 * statement into words. Quotes group words and are dropped, escaped characters are taken
 * literally, and `#` comments are skipped. A best-effort reading, not a shell.
 * @param {string} text
 * @param {'bash' | 'powershell'} [shell] decides the escape character: backslash or backtick
 * @returns {string[][]}
 */
export function parseStatements(text, shell = 'bash') {
  const escape = shell === 'powershell' ? '`' : '\\';
  /** @type {string[][]} */
  const statements = [];
  /** @type {string[]} */
  let words = [];
  let word = '';
  let inWord = false;
  /** @type {string | undefined} */
  let quote;
  const endWord = () => {
    if (inWord) words.push(word);
    word = '';
    inWord = false;
  };
  const endStatement = () => {
    endWord();
    if (words.length > 0) statements.push(words);
    words = [];
  };
  const source = stripHereText(text);
  for (let index = 0; index < source.length; index += 1) {
    const char = source[index] ?? '';
    const next = source[index + 1];
    if (quote === "'") {
      // Nothing is special inside single quotes.
      if (char === "'") quote = undefined;
      else word += char;
    } else if (char === escape && next !== undefined) {
      if (quote && shell === 'bash' && !'"\\$`'.includes(next)) {
        // Inside a double-quoted bash string a backslash only escapes these four characters.
        word += char;
      } else {
        // An escaped line break continues the line; any other escaped character is literal.
        if (next !== '\n') word += next;
        inWord = true;
        index += 1;
      }
    } else if (quote) {
      if (char === quote) quote = undefined;
      else word += char;
    } else if (char === '#' && !inWord) {
      while (index + 1 < source.length && source[index + 1] !== '\n') index += 1;
    } else if (char === '"' || char === "'") {
      quote = char;
      inWord = true;
    } else if (char === '\n' || char === '\r' || char === ';' || char === '|' || char === '&') {
      endStatement();
    } else if (char === ' ' || char === '\t') {
      endWord();
    } else if (!inWord && (char === '(' || char === '{')) {
      // `(git …)` and `$(git …)`: the grouping character is not part of the command name.
    } else {
      word += char;
      inWord = true;
    }
  }
  endStatement();
  return statements;
}

/**
 * Git Bash on Windows writes D:\src as /d/src. Elsewhere /d/src is an ordinary path.
 * @param {string} path
 * @param {string} [platform]
 */
export function fromMsysPath(path, platform = process.platform) {
  if (platform !== 'win32') return path;
  const drive = /^\/([a-zA-Z])(\/.*)?$/.exec(path);
  return drive ? `${drive[1]}:${drive[2] ?? '/'}` : path;
}

/**
 * @param {string | undefined} base undefined when the current directory is not known
 * @param {string} target
 * @returns {string | undefined} undefined when the text does not say which directory it is:
 *   a variable, `~`, `-`, or a relative path from an unknown directory
 */
function resolveDir(base, target) {
  if (/[$%`*?]/.test(target) || target.startsWith('~') || target === '-') return undefined;
  const path = fromMsysPath(target);
  if (isAbsolute(path)) return resolve(path);
  return base === undefined ? undefined : resolve(base, path);
}

/**
 * The program a word names: `git` for `git`, `git.exe` and `C:/Program Files/Git/cmd/git.exe`.
 * @param {string} word
 */
function commandName(word) {
  const base =
    word
      .replace(/^\$?\(+/, '')
      .split(/[\\/]/)
      .pop() ?? '';
  return base.replace(/\.exe$/i, '').toLowerCase();
}

const CHANGE_DIRECTORY = new Set(['cd', 'chdir', 'pushd', 'set-location', 'sl', 'push-location']);
const RESTORE_DIRECTORY = new Set(['popd', 'pop-location']);
/** Words that run the command that follows them. */
const WRAPPERS = new Set(['command', 'builtin', 'env', 'exec', 'sudo', 'time', 'nohup']);
const GIT_OPTIONS_WITH_VALUE = new Set(['-c', '--git-dir', '--work-tree', '--namespace']);

/** Git subcommands that change the checkout's branch, index or files. */
const CHANGES_CHECKOUT = new Set([
  'add',
  'am',
  'apply',
  'checkout',
  'cherry-pick',
  'clean',
  'commit',
  'merge',
  'mv',
  'pull',
  'rebase',
  'reset',
  'restore',
  'revert',
  'rm',
  'stash',
  'switch',
  'update-ref',
]);

/**
 * Options that turn one of those subcommands into a look or a rehearsal. Listed per subcommand
 * because the same letter means different things: `-n` is a dry run for `git clean`, but
 * `--no-verify` for `git commit`.
 * @type {Record<string, { long: string[], short?: string }>}
 */
const READ_ONLY_OPTIONS = {
  add: { long: ['--dry-run'], short: 'n' },
  apply: { long: ['--check', '--stat', '--numstat', '--summary'] },
  clean: { long: ['--dry-run'], short: 'n' },
  commit: { long: ['--dry-run'] },
  mv: { long: ['--dry-run'], short: 'n' },
  rm: { long: ['--dry-run'], short: 'n' },
};

const LONG_OPTIONS_WITH_VALUE = new Set([
  '--author',
  '--chmod',
  '--cleanup',
  '--date',
  '--directory',
  '--exclude',
  '--file',
  '--fixup',
  '--include',
  '--message',
  '--pathspec-from-file',
  '--reedit-message',
  '--reuse-message',
  '--squash',
  '--template',
]);

/**
 * Short options whose next word is their value, per subcommand: `-m` takes a message for
 * `git commit` and `git stash push`, but renames for `git branch`.
 * @type {Record<string, string>}
 */
const SHORT_OPTIONS_WITH_VALUE = { commit: 'mFCct', stash: 'm', clean: 'e' };

/**
 * Whether the next word is this option's value, as in `-m <message>` or `-am <message>`.
 * @param {string} subcommand
 * @param {string} option
 */
function takesValue(subcommand, option) {
  if (LONG_OPTIONS_WITH_VALUE.has(option)) return true;
  const letters = SHORT_OPTIONS_WITH_VALUE[subcommand] ?? '';
  return /^-[a-zA-Z]+$/.test(option) && letters.includes(option.slice(-1));
}

/**
 * Whether a subcommand from CHANGES_CHECKOUT is used in a way that changes nothing: asking for
 * help, listing or showing stashes, or a dry run.
 * @param {string} subcommand
 * @param {string[]} args the words after the subcommand
 */
function isReadOnlyUse(subcommand, args) {
  // After `--` come file names, which may look like options. The word after an option that takes
  // a value is that value, whatever it looks like: `git commit -m --dry-run` does commit.
  const end = args.indexOf('--');
  const words = (end === -1 ? args : args.slice(0, end)).filter(
    (_word, index, all) => !takesValue(subcommand, all[index - 1] ?? ''),
  );
  const options = words.filter((word) => word.startsWith('-'));
  if (options.includes('--help') || options.includes('-h')) return true;
  if (subcommand === 'stash') {
    const action = words.find((word) => !word.startsWith('-'));
    return action === 'list' || action === 'show';
  }
  const readOnly = READ_ONLY_OPTIONS[subcommand];
  if (!readOnly) return false;
  // `git apply --check --apply` does apply the patch.
  if (
    subcommand === 'apply' &&
    options.some((option) => /^--(apply|index|cached|3way)$/.test(option))
  ) {
    return false;
  }
  const { long, short } = readOnly;
  return options.some(
    (option) =>
      long.includes(option) ||
      (short !== undefined && /^-[a-zA-Z]+$/.test(option) && option.includes(short)),
  );
}

const USE_WORKTREE =
  '主目录永远停在 main，不在里面编辑、提交或切换分支。请在 Issue 的工作树里做：node scripts/workspace.mjs start <Issue 编号> <类型> <英文名>（或 /start <编号>），然后先进入工作树目录再运行命令。';

/**
 * @param {string[]} args the words after `git push`
 * @param {Place} place
 * @returns {string | undefined} why the push is refused
 */
function refusePush(args, place) {
  const flags = args.filter((arg) => arg.startsWith('-'));
  const [, ...refspecs] = args.filter((arg) => !arg.startsWith('-'));
  if (flags.some((flag) => flag === '--force' || /^-[a-zA-Z]*f/.test(flag))) {
    return '已拒绝：强制推送要用 --force-with-lease，不能用 --force 或 -f。';
  }
  if (refspecs.some((refspec) => refspec.startsWith('+'))) {
    return '已拒绝：以 + 开头的推送目标是强制推送，请用 --force-with-lease。';
  }
  if (flags.includes('--all') || flags.includes('--mirror')) {
    return '已拒绝：--all 和 --mirror 会连 main 一起推送。请写明要推送的分支名。';
  }
  for (const refspec of refspecs) {
    const target = (refspec.includes(':') ? refspec.slice(refspec.indexOf(':') + 1) : refspec)
      .replace(/^refs\/heads\//, '')
      .trim();
    if (target === 'main') {
      return '已拒绝：不能推送到 main。main 只接受 GitHub 上合并的 PR，请推送 Issue 的分支。';
    }
    if (refspec === 'HEAD' || refspec === '@') {
      return '已拒绝：推送时要写明分支名，不写 HEAD。HEAD 是“当前所在的分支”，位置错了就会推到别的分支。';
    }
  }
  if (refspecs.length === 0 && place === 'primary') {
    return `已拒绝：主目录的当前分支是 main，不能从这里推送。${USE_WORKTREE}`;
  }
  return undefined;
}

/**
 * @param {string[]} words one statement starting with `git`
 * @param {string | undefined} dir the directory the statement runs in, if it is known
 * @param {(dir: string) => Place} place
 * @returns {string | undefined}
 */
function refuseGit(words, dir, place) {
  let index = 1;
  let where = dir;
  while (index < words.length && words[index]?.startsWith('-')) {
    const option = words[index] ?? '';
    if (option === '-C') where = resolveDir(where, words[index + 1] ?? '.');
    index += option === '-C' || GIT_OPTIONS_WITH_VALUE.has(option) ? 2 : 1;
  }
  const subcommand = words[index]?.toLowerCase();
  const args = words.slice(index + 1);
  const here = where === undefined ? 'elsewhere' : place(where);
  if (!subcommand || here === 'elsewhere') return undefined;

  if (subcommand === 'push') return refusePush(args, here);
  if (here !== 'primary') return undefined;
  // Creating and deleting branches is fine; moving or renaming one (main included) is not.
  const movesBranch =
    subcommand === 'branch' &&
    args.some((arg) => ['-f', '--force', '-m', '-M', '--move'].includes(arg));
  if (!CHANGES_CHECKOUT.has(subcommand) && !movesBranch) return undefined;
  if (isReadOnlyUse(subcommand, args)) return undefined;
  // Fast-forwarding main to origin/main is the one way the primary checkout moves.
  if ((subcommand === 'pull' || subcommand === 'merge') && args.includes('--ff-only')) {
    return undefined;
  }
  return `已拒绝：不能在主目录里运行 git ${subcommand}。${USE_WORKTREE}`;
}

/**
 * @param {string[]} words one statement starting with `gh`
 * @param {Place} here
 * @returns {string | undefined}
 */
function refuseGh(words, here) {
  // `gh -R owner/name pr merge`: the repository option and its value come before the command.
  const [group, action] = words
    .slice(1)
    .filter(
      (word, index, rest) =>
        !word.startsWith('-') && !['-R', '--repo'].includes(rest[index - 1] ?? ''),
    )
    .map((word) => word.toLowerCase());
  if (group === 'auth' && (action === 'login' || action === 'logout' || action === 'switch')) {
    return `已拒绝：gh auth ${action} 由用户本人操作。GitHub 账号的登录和切换不由 Claude 执行。`;
  }
  if (group === 'pr' && action === 'merge' && here !== 'elsewhere') {
    return '已拒绝：合并 PR 由用户执行（验收清单全部勾选、检查全部通过之后）。';
  }
  return undefined;
}

/**
 * Decides whether a Bash or PowerShell command may run.
 * @param {string} command
 * @param {string} cwd the session's working directory
 * @param {(dir: string) => Place} [place]
 * @param {'bash' | 'powershell'} [shell]
 * @returns {string | undefined} the reason for refusing, or undefined to stay out of the way
 */
export function refuseCommand(command, cwd, place = placeOf, shell = 'bash') {
  /** @type {string | undefined} undefined once the text no longer says where we are */
  let dir = resolve(cwd);
  /** @type {(string | undefined)[]} */
  const pushed = [];
  for (const statement of parseStatements(command, shell)) {
    // Skip what only prepares the command: `NAME=value` words and wrappers such as `env`.
    const start = statement.findIndex(
      (word) => !/^[A-Za-z_]\w*=/.test(word) && !WRAPPERS.has(commandName(word)),
    );
    if (start === -1) continue;
    const words = statement.slice(start);
    const name = commandName(words[0] ?? '');
    if (CHANGE_DIRECTORY.has(name)) {
      if (name === 'pushd' || name === 'push-location') pushed.push(dir);
      const target = words.slice(1).find((word) => word === '-' || !word.startsWith('-'));
      if (target) dir = resolveDir(dir, target);
      continue;
    }
    if (RESTORE_DIRECTORY.has(name)) {
      dir = pushed.pop();
      continue;
    }
    const reason =
      name === 'git'
        ? refuseGit(words, dir, place)
        : name === 'gh'
          ? refuseGh(words, dir === undefined ? 'elsewhere' : place(dir))
          : undefined;
    if (reason) return reason;
  }
  return undefined;
}

/**
 * Decides whether a file may be edited: not when it is a file of the primary checkout.
 * Files that Git ignores there (local settings, build output) are left alone.
 * @param {string} filePath
 * @param {string} cwd
 * @param {(dir: string) => Place} [place]
 * @param {(file: string) => boolean} [ignored]
 * @returns {string | undefined}
 */
export function refuseEdit(filePath, cwd, place = placeOf, ignored = isIgnored) {
  const given = fromMsysPath(filePath);
  const file = isAbsolute(given) ? resolve(given) : resolve(cwd, given);
  if (place(dirname(file)) !== 'primary' || ignored(file)) return undefined;
  return `已拒绝：不能编辑主目录里的文件 ${file}。${USE_WORKTREE} 编辑时用工作树里的绝对路径。`;
}

/** @param {string} file */
function isIgnored(file) {
  const dir = nearestExisting(dirname(file));
  return spawnSync('git', ['check-ignore', '--quiet', '--', file], { cwd: dir }).status === 0;
}

/**
 * Says which of the two session roles this session has (Wakarito #50): a session started in the
 * primary checkout coordinates, a session started in an issue's worktree works on that issue.
 * A default way of working, not a rule that anything enforces. While the user works over Remote
 * Control an issue's session also starts in the primary checkout (#149). The hook cannot tell: it
 * runs before the title and the first message reach the transcript, so its text names the case.
 * @param {'primary' | 'worktree'} here where the session started
 * @param {string} branch
 * @param {number[]} [issues] every issue of the branch, main issue first (#115)
 */
export function describeRole(here, branch, issues = []) {
  if (here === 'primary') {
    return `- 这是调度会话：讨论、/issue、/start、/done；实现默认交给各个 Issue 的专属会话（/start 建好工作树后交接）。这是默认做法，不强制：用户要求在这个会话里处理 Issue 时，每条命令先进入工作树目录，编辑用工作树里的绝对路径。例外：第一条消息（交接说明）写明你负责某个 Issue 时，以它为准，你是那个 Issue 的专属会话，先用 EnterWorktree 进入它的工作树（用户远程操作时的交接，#149）。当前目录是主目录，分支：${branch}。主目录永远停在 main，不在里面编辑、提交或切换分支。`;
  }
  const only =
    issues.length > 1
      ? `只处理这 ${issues.length} 个 Issue（共用一个工作树和一个 PR，命令里用主编号 ${issues[0]}）`
      : '只处理这个 Issue';
  const rest = `${only}；要处理别的 Issue，请在主目录会话里用 /start。当前目录是它的工作树，分支：${branch}。命令直接在当前目录运行，不需要先 cd；/done 在主目录会话里调用。`;
  const issue = issueOfBranch(branch);
  if (issue === undefined) {
    return `- 这是一个 Issue 的专属会话，${rest}分支名不符合“<类型>/<编号>-<英文名>”的约定，读不出 Issue 编号：先向用户确认是哪个 Issue。`;
  }
  return `- 这是 Issue ${issueList(issues.length > 1 ? issues : [issue])} 的专属会话，${rest}`;
}

/** How long the session-start hook waits for GitHub; the hook itself is given 15 seconds. */
const GH_TIMEOUT_MS = 5000;

/**
 * The head branch names of recently merged pull requests, asked of GitHub in one query.
 * @param {string} cwd
 * @param {typeof spawnSync} [run]
 * @returns {string[] | undefined} undefined when `gh` is missing, signed out, slow or says nonsense
 */
export function mergedBranches(cwd, run = spawnSync) {
  try {
    const result = run(
      'gh',
      ['pr', 'list', '--state', 'merged', '--limit', '200', '--json', 'headRefName'],
      { cwd, encoding: 'utf8', timeout: GH_TIMEOUT_MS, windowsHide: true },
    );
    if (result.error || result.status !== 0) return undefined;
    /** @type {unknown} */
    const prs = JSON.parse(String(result.stdout));
    if (!Array.isArray(prs)) return undefined;
    return prs
      .map((pr) => (pr && typeof pr === 'object' ? pr.headRefName : undefined))
      .filter((name) => typeof name === 'string');
  } catch {
    return undefined;
  }
}

/**
 * The worktrees whose branch has a merged pull request: `/done` was never run for them.
 * @param {{ path: string, branch: string | undefined }[]} worktrees
 * @param {string[]} merged head branch names of merged pull requests
 * @param {string} primary the primary checkout, which is never one of them
 * @returns {{ path: string, branch: string, issue: number | undefined }[]}
 */
export function unfinishedWorktrees(worktrees, merged, primary) {
  const mergedSet = new Set(merged);
  return worktrees.flatMap(({ path, branch }) =>
    branch !== undefined &&
    branch !== 'main' &&
    canonical(path) !== canonical(primary) &&
    mergedSet.has(branch)
      ? [{ path, branch, issue: issueOfBranch(branch) }]
      : [],
  );
}

/**
 * The reminder lines for worktrees that were never finished with `/done`.
 * @param {{ path: string, branch: string, issue: number | undefined }[]} unfinished
 * @returns {string[]} nothing when there are none
 */
export function describeUnfinished(unfinished) {
  if (unfinished.length === 0) return [];
  return [
    '- 提醒：以下工作树的分支已有合并的 PR，但还没有收尾。在旧工作树里开的会话用的是旧分支上的钩子和技能；告诉用户，并建议在这个会话里逐个运行 /done <编号>（不要自己运行）：',
    ...unfinished.map(
      ({ path, branch, issue }) =>
        `  ${path}（${branch}）→ ${issue === undefined ? '分支名里读不出 Issue 编号，请用户确认' : `/done ${issue}`}`,
    ),
  ];
}

/**
 * @param {string} cwd a directory of the primary checkout
 * @param {(cwd: string) => string[] | undefined} merged
 */
function findUnfinished(cwd, merged) {
  try {
    const top = git(cwd, ['rev-parse', '--show-toplevel']);
    if (!top.ok) return [];
    const worktrees = listWorktrees(top.stdout);
    // Without other worktrees there is nothing to ask GitHub about.
    if (worktrees.length < 2) return [];
    const branches = merged(top.stdout);
    return branches === undefined ? [] : unfinishedWorktrees(worktrees, branches, top.stdout);
  } catch {
    return [];
  }
}

/**
 * Describes where the session is, for the start of its context: a session cannot see the other
 * sessions, but it can know which checkout it is in and which issues have a worktree.
 * In the primary checkout it also reminds of worktrees whose pull request was merged; asking
 * GitHub may fail, and then only that reminder is left out.
 * @param {string} cwd
 * @param {{ merged?: (cwd: string) => string[] | undefined }} [options]
 * @returns {string | undefined} nothing outside this repository
 */
export function describeWorkspace(cwd, { merged = mergedBranches } = {}) {
  const here = placeOf(cwd);
  if (here === 'elsewhere') return undefined;
  const branch =
    git(cwd, ['symbolic-ref', '--quiet', '--short', 'HEAD']).stdout || '（游离的 HEAD）';
  const changes = git(cwd, ['status', '--porcelain']).stdout;
  const worktrees = git(cwd, ['worktree', 'list']).stdout;
  const lines = ['工作区状态（由 SessionStart 钩子在会话开始时读取，之后可能变化）：'];
  lines.push(describeRole(here, branch, issuesOfBranch(cwd, branch)));
  if (here === 'primary') {
    if (branch !== 'main') {
      lines.push('- 警告：主目录不在 main 上。先告诉用户，不要自己切换分支。');
    }
    if (changes) {
      lines.push('- 警告：主目录里有未提交的改动。先告诉用户，不要自己处理。');
    }
  }
  lines.push('- 工作树列表（别的会话可能正在使用其中的目录，不要改动别的 Issue 的工作树）：');
  lines.push(...worktrees.split('\n').map((line) => `  ${line}`));
  if (here === 'primary') lines.push(...describeUnfinished(findUnfinished(cwd, merged)));
  return lines.join('\n');
}

/** @returns {Promise<string>} */
async function readStdin() {
  let text = '';
  for await (const chunk of process.stdin) text += chunk;
  return text;
}

/** @param {string} reason */
function deny(reason) {
  console.log(
    JSON.stringify({
      hookSpecificOutput: {
        hookEventName: 'PreToolUse',
        permissionDecision: 'deny',
        permissionDecisionReason: reason,
      },
    }),
  );
}

async function main() {
  const mode = process.argv[2];
  /** @type {{ cwd?: string, tool_name?: string, tool_input?: Record<string, unknown> }} */
  const input = JSON.parse((await readStdin()) || '{}');
  const cwd = typeof input.cwd === 'string' ? input.cwd : process.cwd();
  const toolInput = input.tool_input ?? {};
  if (mode === 'pre-command') {
    const command = toolInput['command'];
    const shell = /powershell/i.test(input.tool_name ?? '') ? 'powershell' : 'bash';
    const reason =
      typeof command === 'string' ? refuseCommand(command, cwd, placeOf, shell) : undefined;
    if (reason) deny(reason);
  } else if (mode === 'pre-edit') {
    const file = toolInput['file_path'] ?? toolInput['notebook_path'];
    const reason = typeof file === 'string' ? refuseEdit(file, cwd) : undefined;
    if (reason) deny(reason);
  } else if (mode === 'session-start') {
    const context = describeWorkspace(cwd);
    if (context) {
      console.log(
        JSON.stringify({
          hookSpecificOutput: { hookEventName: 'SessionStart', additionalContext: context },
        }),
      );
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  // Fail open: a broken hook must never block the session. Exit code 0 with no output means
  // "no decision".
  main().catch((error) => {
    console.error(`claude-hooks: ${error instanceof Error ? error.message : String(error)}`);
  });
}
