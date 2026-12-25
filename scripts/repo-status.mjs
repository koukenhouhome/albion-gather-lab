// @ts-check
// Collects the facts /next needs to say what to do next (#116) and prints them as compact JSON.
// It only reports; ordering and judgement are the skill's job (.claude/skills/next/SKILL.md).
//
//   node scripts/repo-status.mjs
//
// Read-only: `git fetch` updates the remote-tracking refs and brings commits, nothing else changes. Git runs
// with --no-optional-locks, so looking at a worktree does not touch its index while another
// session works there, and the trial merge writes its objects to a temporary folder.
//
// A query that fails must not look like "there is none": its value is null and `notFound` says
// what is missing and why. Everything else is still printed. A field that is left out means none.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseSections } from './check-pr.mjs';
import { unfinishedWorktrees } from './claude-hooks.mjs';
import {
  WorkspaceError,
  issuesOfBranch,
  listWorktrees,
  ownIssues,
  pendingDecision,
  primaryRoot,
} from './workspace.mjs';

const MAX_BUFFER = 64 * 1024 * 1024;
const TIMEOUT_MS = 60_000;

/** How many entries each GitHub list asks for; a full list is reported as possibly cut off. */
export const LIMITS = { prs: 100, issues: 200, merged: 200 };

/** GitHub computes the merge state in the background; UNKNOWN is asked again this often. */
export const UNKNOWN_RETRIES = 3;
const UNKNOWN_WAIT_MS = 3000;

/** Longest quoted line; a longer one ends in “……”. */
const LINE_LENGTH = 220;

/** Most changed files listed per worktree; `changedCount` always gives the full number. */
const CHANGED_SHOWN = 30;

/**
 * @typedef {{
 *   number: number, title: string, url: string, headRefName: string, headRefOid: string,
 *   baseRefName: string, isDraft: boolean, mergeable: string, mergeStateStatus: string,
 *   updatedAt: string, body: string,
 *   statusCheckRollup: Check[] | null,
 *   comments: { createdAt: string }[],
 *   closingIssuesReferences: { number: number, url: string }[],
 * }} Pr
 * @typedef {{
 *   name?: string, workflowName?: string, status?: string, conclusion?: string | null,
 *   startedAt?: string, context?: string, state?: string,
 * }} Check
 * @typedef {{
 *   number: number, title: string, body: string, updatedAt: string,
 *   labels: { name: string }[], milestone: { title: string } | null,
 *   assignees: { login: string }[], comments: { body: string, createdAt: string }[],
 * }} Issue
 * @typedef {{ title: string, number: number, open: number, dueOn: string | null, description: string | null }} Milestone
 *
 * What the report reads from GitHub. The default runs the GitHub CLI; tests pass a fake.
 * @typedef {{
 *   openPrs: () => Pr[],
 *   mergeState: (pr: number) => { mergeable: string, mergeStateStatus: string },
 *   mergedPrs: () => { number: number, headRefName: string, headRefOid: string }[],
 *   issues: () => Issue[],
 *   milestones: () => Milestone[],
 *   states: (numbers: number[]) => Map<number, string>,
 * }} StatusGitHub
 * @typedef {{ what: string, reason: string }} Missing
 */

/**
 * @param {string} cwd
 * @param {string[]} args
 * @param {Record<string, string>} [env]
 */
function git(cwd, args, env = {}) {
  const result = spawnSync('git', ['--no-optional-locks', ...args], {
    cwd,
    encoding: 'utf8',
    maxBuffer: MAX_BUFFER,
    timeout: TIMEOUT_MS,
    env: { ...process.env, ...env },
  });
  return {
    status: result.error ? null : result.status,
    stdout: result.stdout ?? '',
    stderr: result.error ? result.error.message : (result.stderr ?? '').trim(),
  };
}

/**
 * @param {string} cwd
 * @param {string[]} args
 */
function mustGit(cwd, args) {
  const result = git(cwd, args);
  if (result.status !== 0) throw new Error(`git ${args.join(' ')} 失败：${result.stderr}`);
  return result.stdout.trim();
}

/**
 * Makes sure the last commit of a merged pull request is here. After "Update branch" it is a merge
 * commit made on GitHub, and GitHub deletes the branch on merge, so a plain fetch never brings it;
 * comparing with it would fail with "bad object", as if the repository were damaged (#156).
 * @param {string} primary
 * @param {{ number: number, headRefOid: string }} pr
 */
function fetchPrHead(primary, pr) {
  if (git(primary, ['cat-file', '-e', `${pr.headRefOid}^{commit}`]).status === 0) return;
  const ref = `pull/${pr.number}/head`;
  const fetched = git(primary, ['fetch', '--quiet', '--no-write-fetch-head', 'origin', ref]);
  if (fetched.status !== 0) {
    throw new Error(
      `本地没有 PR #${pr.number} 的最新提交（合并前点过“Update branch”时正常，仓库没有损坏），取回也失败了：git fetch origin ${ref}：${fetched.stderr}`,
    );
  }
}

/** @param {string} text the output of a Git command with -z */
const zeroSeparated = (text) => text.split('\0').filter(Boolean);

/**
 * @param {string} cwd
 * @param {typeof spawnSync} [run]
 * @returns {StatusGitHub}
 */
export function statusGithubCli(cwd, run = spawnSync) {
  /** @param {string[]} args */
  const raw = (args) => {
    const result = run('gh', args, {
      cwd,
      encoding: 'utf8',
      maxBuffer: MAX_BUFFER,
      timeout: TIMEOUT_MS,
      windowsHide: true,
    });
    const stderr = result.error ? result.error.message : String(result.stderr ?? '').trim();
    return {
      ok: !result.error && result.status === 0,
      stdout: String(result.stdout ?? ''),
      stderr,
    };
  };
  /** @param {string[]} args */
  const json = (args) => {
    const result = raw(args);
    if (!result.ok) throw new Error(`gh ${args.slice(0, 2).join(' ')} 失败：${result.stderr}`);
    return JSON.parse(result.stdout);
  };
  return {
    openPrs: () =>
      json([
        ...['pr', 'list', '--state', 'open', '--limit', String(LIMITS.prs), '--json'],
        'number,title,url,headRefName,headRefOid,baseRefName,isDraft,mergeable,mergeStateStatus,updatedAt,body,statusCheckRollup,comments,closingIssuesReferences',
      ]),
    mergeState: (pr) => json(['pr', 'view', String(pr), '--json', 'mergeable,mergeStateStatus']),
    mergedPrs: () =>
      json([
        ...['pr', 'list', '--state', 'merged', '--limit', String(LIMITS.merged), '--json'],
        'number,headRefName,headRefOid',
      ]),
    issues: () =>
      json([
        ...['issue', 'list', '--state', 'open', '--limit', String(LIMITS.issues), '--json'],
        'number,title,body,updatedAt,labels,milestone,assignees,comments',
      ]),
    milestones: () =>
      json([
        'api',
        'repos/{owner}/{repo}/milestones?state=open&per_page=100',
        '--jq',
        '[.[] | {title, number, open: .open_issues, dueOn: .due_on, description}]',
      ]),
    states: (numbers) => {
      if (numbers.length === 0) return new Map();
      // One query for all numbers. The two `state` fields have different types, so each needs its
      // own alias.
      const fields = numbers.map(
        (number) =>
          `n${number}: issueOrPullRequest(number: ${number}) { ... on Issue { issue: state stateReason } ... on PullRequest { pr: state } }`,
      );
      const query = `query($owner: String!, $name: String!) { repository(owner: $owner, name: $name) { ${fields.join(' ')} } }`;
      const result = raw([
        ...['api', 'graphql', '-F', 'owner={owner}', '-F', 'name={repo}'],
        ...['-f', `query=${query}`],
      ]);
      // A number that does not exist makes gh fail, but the answers for the others are there.
      /** @type {Record<string, { issue?: string, stateReason?: string | null, pr?: string } | null> | undefined} */
      let repository;
      try {
        repository = JSON.parse(result.stdout).data?.repository;
      } catch {
        // Not JSON: reported below with what gh said.
      }
      if (!repository) throw new Error(`gh api graphql 失败：${result.stderr}`);
      /** @type {Map<number, string>} */
      const states = new Map();
      for (const number of numbers) {
        const entry = repository[`n${number}`];
        if (entry?.pr) states.set(number, `PR ${entry.pr}`);
        else if (entry?.issue) {
          const dropped = entry.stateReason === 'NOT_PLANNED' || entry.stateReason === 'DUPLICATE';
          states.set(number, dropped ? `${entry.issue} (${entry.stateReason})` : entry.issue);
        }
      }
      return states;
    },
  };
}

/** @param {string} line */
function shorten(line) {
  const text = line.trim();
  return text.length > LINE_LENGTH ? `${text.slice(0, LINE_LENGTH)}……` : text;
}

/**
 * The state of a pull request's checks. A check that ran again counts only once, with its latest run.
 * @param {Check[] | null} rollup
 */
export function ciSummary(rollup) {
  /** @type {Map<string, Check>} */
  const latest = new Map();
  for (const check of rollup ?? []) {
    const key = `${check.workflowName ?? ''}/${check.name ?? check.context ?? ''}`;
    const known = latest.get(key);
    if (!known || (check.startedAt ?? '') >= (known.startedAt ?? '')) latest.set(key, check);
  }
  const failed = [];
  const pending = [];
  for (const check of latest.values()) {
    const name = check.name ?? check.context ?? '（没有名字的检查）';
    // A check run has status and conclusion; an old-style commit status has only state.
    const result =
      check.state ?? (check.status === 'COMPLETED' ? check.conclusion : undefined) ?? 'PENDING';
    if (['PENDING', 'EXPECTED'].includes(result)) pending.push(name);
    else if (!['SUCCESS', 'NEUTRAL', 'SKIPPED'].includes(result)) failed.push(name);
  }
  const state =
    latest.size === 0
      ? 'none'
      : failed.length > 0
        ? 'failed'
        : pending.length > 0
          ? 'pending'
          : 'passed';
  return {
    state,
    ...(failed.length > 0 ? { failed } : {}),
    ...(pending.length > 0 ? { pending } : {}),
  };
}

/**
 * @param {string} body
 * @returns {string | undefined} e.g. `2/5`; undefined without boxes (a docs-only PR has none)
 */
export function acceptanceBoxes(body) {
  const boxes = (parseSections(body).get('用户验收') ?? '').match(/^\s*[-*] \[[ xX]\]/gm) ?? [];
  if (boxes.length === 0) return undefined;
  return `${boxes.filter((box) => /[xX]/.test(box)).length}/${boxes.length}`;
}

/** Repositories whose issues are quoted here as `<name> #12`; those numbers are not ours. */
const OTHER_REPOSITORY = /(?:Wakarito|dotfiles)\s*$/i;

/**
 * The issue and pull request numbers a text mentions, without those of other repositories.
 * @param {string} text
 * @returns {number[]}
 */
export function mentionedNumbers(text) {
  const numbers = [...text.matchAll(/(?<![\w/&])#([1-9]\d*)\b/g)]
    .filter((match) => !OTHER_REPOSITORY.test(text.slice(0, match.index)))
    .map((match) => Number(match[1]));
  return [...new Set(numbers)];
}

/**
 * The lines that speak about dependencies or order, quoted as they are: there is no fixed format,
 * so understanding them is left to the reader. Words about order alone are too common to quote,
 * so such a line also has to name an issue.
 * @param {string} text
 * @param {number} self the issue's own number
 * @returns {{ line: string, numbers: number[] }[]}
 */
export function dependencyLines(text, self) {
  return text.split(/\r?\n/).flatMap((line) => {
    const numbers = mentionedNumbers(line).filter((number) => number !== self);
    const ordered = /先做|再做|之后做|不并行|不能并行|阻塞|等.{0,20}(完成|合并)/.test(line);
    if (!/依赖/.test(line) && !(ordered && numbers.length > 0)) return [];
    return [{ line: shorten(line), numbers }];
  });
}

/**
 * Open acceptance criteria that seem to need the running game: a hint from their wording, which
 * misses some and catches some that only read old recordings.
 * @param {string} body
 * @returns {string[]}
 */
export function gameCriteria(body) {
  return body
    .split(/\r?\n/)
    .filter(
      (line) =>
        /^\s*[-*] \[ \]/.test(line) &&
        !/~~/.test(line) &&
        /(进|启动|打开)游戏|游戏(里|中|内(?!层))|另录|录制|演示|实测|连续采/.test(line),
    )
    .map((line) => shorten(line.replace(/^\s*[-*] \[ \]\s*/, '')));
}

/**
 * The repository's files a text mentions, by full path or by an ending that only one file has:
 * `live.py` names packages/…/live.py, but `SKILL.md` could be any of several and is left out.
 * @param {string} text
 * @param {readonly string[]} files
 * @returns {string[]}
 */
export function mentionedFiles(text, files) {
  const known = new Set(files);
  /** @type {Set<string>} */
  const found = new Set();
  for (const [token] of text.matchAll(/[\w.-]+(?:[\\/][\w.-]+)*\.\w+/g)) {
    const path = token.replace(/\\/g, '/').replace(/^\.\//, '');
    if (known.has(path)) {
      found.add(path);
      continue;
    }
    const matches = files.filter((file) => file.endsWith(`/${path}`));
    if (matches.length === 1 && matches[0]) found.add(matches[0]);
  }
  return [...found].sort();
}

/** An issue that collects others or stays open for good is never something to start (#36, #117). */
const TRACKING_TITLE = /跟踪 ?Issue|长期打开/i;

/**
 * The files that conflict when a commit is merged into its base, from a trial merge that writes
 * its objects into a temporary folder instead of the repository.
 * @param {string} primary
 * @param {string} base
 * @param {string} head
 * @returns {string[]}
 */
export function conflictFiles(primary, base, head) {
  const objects = resolve(primary, mustGit(primary, ['rev-parse', '--git-path', 'objects']));
  const scratch = mkdtempSync(join(tmpdir(), 'repo-status-'));
  try {
    const merged = git(
      primary,
      ['merge-tree', '--write-tree', '--name-only', '--no-messages', '-z', base, head],
      { GIT_OBJECT_DIRECTORY: scratch, GIT_ALTERNATE_OBJECT_DIRECTORIES: objects },
    );
    // 0 is a clean merge, 1 a conflict, but also a commit that is not here: then no tree is
    // printed, which is otherwise always the first entry.
    if ((merged.status !== 0 && merged.status !== 1) || merged.stdout === '') {
      throw new Error(`git merge-tree 失败：${merged.stderr}`);
    }
    return zeroSeparated(merged.stdout).slice(1);
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}

/** @param {number} ms */
const sleepSync = (ms) => void Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);

/**
 * @param {{
 *   cwd: string,
 *   github?: StatusGitHub,
 *   sleep?: (ms: number) => void,
 *   now?: Date,
 * }} options
 */
export function collectStatus({ cwd, github, sleep = sleepSync, now = new Date() }) {
  const primary = primaryRoot(cwd);
  const hub = github ?? statusGithubCli(primary);
  /** @type {Missing[]} */
  const notFound = [];

  /**
   * Runs one query; a failure becomes an entry in `notFound` and the value null.
   * @template T
   * @param {string} what
   * @param {() => T} query
   * @returns {T | null}
   */
  const ask = (what, query) => {
    try {
      return query();
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      notFound.push({ what, reason: `没查到：${reason}` });
      return null;
    }
  };
  /**
   * @template {unknown[]} T
   * @param {string} what
   * @param {number} limit
   * @param {T | null} list
   */
  const warnWhenFull = (what, limit, list) => {
    if (list && list.length >= limit) {
      notFound.push({ what, reason: `没查到：只取了前 ${limit} 个，可能还有更多` });
    }
  };

  const fetched =
    ask('git fetch（远端的最新提交；下面和 origin/main 的比较可能过期）', () =>
      mustGit(primary, ['fetch', '--quiet', '--prune', 'origin']),
    ) !== null;

  const openPrs = ask('开着的 PR', hub.openPrs);
  const merged = ask('已合并的 PR（哪些工作树还没收尾）', hub.mergedPrs);
  const issues = ask('开放的 Issue', hub.issues);
  const milestones = ask('里程碑', hub.milestones);
  warnWhenFull('开着的 PR', LIMITS.prs, openPrs);
  warnWhenFull('开放的 Issue', LIMITS.issues, issues);

  const mainCheckout = ask('主目录', () => ({
    path: primary,
    branch: git(primary, ['symbolic-ref', '--quiet', '--short', 'HEAD']).stdout.trim() || null,
    uncommitted: lineCount(mustGit(primary, ['status', '--porcelain'])),
    // Without a fetch the last known origin/main would make an old checkout look up to date.
    behind: fetched
      ? Number(mustGit(primary, ['rev-list', '--count', 'HEAD..refs/remotes/origin/main']))
      : null,
  }));

  const pullRequests =
    openPrs?.map((pr) => {
      let { mergeable, mergeStateStatus } = pr;
      const unknown = () => mergeable === 'UNKNOWN' || mergeStateStatus === 'UNKNOWN';
      ask(`PR #${pr.number} 的合并状态`, () => {
        for (let attempt = 0; attempt < UNKNOWN_RETRIES && unknown(); attempt += 1) {
          sleep(UNKNOWN_WAIT_MS);
          ({ mergeable, mergeStateStatus } = hub.mergeState(pr.number));
        }
        if (unknown()) throw new Error(`GitHub 还没有算完，重试 ${UNKNOWN_RETRIES} 次仍是 UNKNOWN`);
      });
      const conflicts =
        mergeable === 'CONFLICTING'
          ? ask(`PR #${pr.number} 的冲突文件`, () => {
              const files = conflictFiles(
                primary,
                `refs/remotes/origin/${pr.baseRefName}`,
                pr.headRefOid,
              );
              if (files.length === 0) {
                throw new Error('GitHub 说有冲突，本机试合并却没有，可能是远端引用过期');
              }
              return files;
            })
          : undefined;
      const boxes = acceptanceBoxes(pr.body);
      const lastComment = pr.comments
        .map((comment) => comment.createdAt)
        .sort()
        .at(-1);
      return {
        number: pr.number,
        title: pr.title,
        branch: pr.headRefName,
        closes: ownIssues(pr.url, pr.closingIssuesReferences),
        ...(pr.isDraft ? { draft: true } : {}),
        mergeable,
        mergeState: mergeStateStatus,
        ...(conflicts === undefined ? {} : { conflicts }),
        ci: ciSummary(pr.statusCheckRollup),
        ...(boxes ? { acceptance: boxes } : {}),
        ...(lastComment ? { lastComment: localTime(lastComment) } : {}),
        updatedAt: localTime(pr.updatedAt),
      };
    }) ?? null;

  /** Every file a worktree changes, for the overlaps; `worktrees` lists only the first ones. */
  /** @type {Map<number, string[]>} */
  const changedBy = new Map();
  const entries = ask('工作树列表', () =>
    // Git always lists the primary checkout first.
    listWorktrees(primary).slice(1),
  );
  const openBranches = new Set(openPrs?.map((pr) => pr.headRefName));
  const unfinished = new Set(
    unfinishedWorktrees(
      entries ?? [],
      (openPrs && merged?.map((pr) => pr.headRefName)) ?? [],
      primary,
    )
      // A branch with an open pull request is still being worked on, whatever was merged before.
      .filter(({ branch }) => !openBranches.has(branch))
      .map(({ path }) => path),
  );
  // A branch in neither list may belong to a pull request that was merged before the oldest one here.
  const cutOff = merged !== null && merged.length >= LIMITS.merged;
  /** @param {string | undefined} branch */
  const mergedUnknown = (branch) =>
    !merged ||
    !openPrs ||
    (cutOff &&
      branch !== undefined &&
      !openBranches.has(branch) &&
      !merged.some((pr) => pr.headRefName === branch));
  if (cutOff && entries?.some(({ branch }) => mergedUnknown(branch))) {
    warnWhenFull('已合并的 PR（哪些工作树还没收尾）', LIMITS.merged, merged);
  }
  const worktrees =
    entries?.map(({ path, branch }) => {
      const numbers = branch === undefined ? [] : issuesOfBranch(primary, branch);
      const mergedPr = unfinished.has(path)
        ? merged?.find((pr) => pr.headRefName === branch)
        : undefined;
      const pr = openPrs?.find((each) => each.headRefName === branch);
      const local = ask(`工作树 ${path} 的状态`, () => {
        // A half-deleted worktree without its .git file would answer for the checkout around it.
        if (existsSync(path) && !existsSync(join(path, '.git'))) {
          throw new Error('.git 文件不在了，目录可能只删到一半');
        }
        const uncommitted = lineCount(mustGit(path, ['status', '--porcelain']));
        // A merged branch is deleted on GitHub, so its commits are compared with the pull request.
        const pushed = mergedPr ? [mergedPr.headRefOid] : [];
        const unpushed = ask(`工作树 ${path} 未推送的提交`, () => {
          if (mergedPr) fetchPrHead(primary, mergedPr);
          return Number(
            mustGit(path, ['rev-list', '--count', 'HEAD', '--not', '--remotes=origin', ...pushed]),
          );
        });
        const changed = [
          ...zeroSeparated(
            mustGit(path, [
              'diff',
              '--name-only',
              '-z',
              '--merge-base',
              'refs/remotes/origin/main',
            ]),
          ),
          ...zeroSeparated(mustGit(path, ['ls-files', '--others', '--exclude-standard', '-z'])),
        ];
        return { uncommitted, unpushed, changed };
      });
      if (local && !mergedPr && numbers[0] !== undefined) changedBy.set(numbers[0], local.changed);
      return {
        path,
        branch: branch ?? null,
        issues: numbers,
        ...(pr ? { pr: pr.number } : {}),
        // null: it was not possible to ask whether the pull request is merged.
        ...(mergedPr || mergedUnknown(branch) ? { mergedNotDone: mergedPr?.number ?? null } : {}),
        uncommitted: local?.uncommitted ?? null,
        unpushed: local?.unpushed ?? null,
        ...(mergedPr
          ? {}
          : {
              changedCount: local?.changed.length ?? null,
              changed: local?.changed.slice(0, CHANGED_SHOWN) ?? null,
            }),
      };
    }) ?? null;

  const files = ask('仓库文件清单（Issue 提到的文件）', () =>
    zeroSeparated(
      mustGit(primary, ['ls-tree', '-r', '--name-only', '-z', 'refs/remotes/origin/main']),
    ),
  );

  const read = issues?.map((issue) => ({
    issue,
    lines: [
      ...dependencyLines(issue.body, issue.number).map((entry) => ({ from: '正文', ...entry })),
      ...issue.comments.flatMap((comment) =>
        dependencyLines(comment.body, issue.number).map((entry) => ({
          from: `评论 ${localTime(comment.createdAt).slice(0, 10)}`,
          ...entry,
        })),
      ),
    ],
    files: files === null ? null : mentionedFiles(issue.body, files),
  }));

  /** @type {Map<number, string>} */
  const states = new Map(issues?.map((issue) => [issue.number, 'OPEN']));
  const others = new Set(read?.flatMap(({ lines }) => lines.flatMap(({ numbers }) => numbers)));
  const toAsk = [...others].filter((number) => !states.has(number)).sort((a, b) => a - b);
  if (toAsk.length > 0) {
    const answers = ask('依赖里提到的编号的状态', () => hub.states(toAsk));
    for (const [number, state] of answers ?? []) states.set(number, state);
    const absent = answers ? toAsk.filter((number) => !answers.has(number)) : [];
    if (absent.length > 0) {
      notFound.push({
        what: `依赖里提到的编号 ${absent.map((number) => `#${number}`).join('、')} 的状态`,
        reason: '没查到：GitHub 没有返回这些编号，可能不存在，或属于别的仓库',
      });
    }
  }

  const openIssues =
    read?.map(({ issue, lines, files: mentioned }) => {
      const game = gameCriteria(issue.body);
      return {
        number: issue.number,
        title: issue.title,
        labels: issue.labels.map((label) => label.name),
        milestone: issue.milestone?.title ?? null,
        ...(issue.assignees.length > 0
          ? { assignees: issue.assignees.map((assignee) => assignee.login) }
          : {}),
        updatedAt: localTime(issue.updatedAt),
        ...(TRACKING_TITLE.test(issue.title) ? { tracking: true } : {}),
        ...(pendingDecision(issue.body) ? { pendingDecision: true } : {}),
        ...(lines.length > 0
          ? {
              dependencies: lines.map(({ from, line, numbers }) => ({
                from,
                line,
                ...(numbers.length > 0
                  ? {
                      states: Object.fromEntries(
                        numbers.map((number) => [`#${number}`, states.get(number) ?? null]),
                      ),
                    }
                  : {}),
              })),
            }
          : {}),
        ...(game.length > 0 ? { maybeNeedsGame: game } : {}),
        ...(mentioned === null || mentioned.length > 0 ? { files: mentioned } : {}),
      };
    }) ?? null;

  const current = milestones
    ?.filter((milestone) => milestone.open > 0)
    .sort((a, b) => a.number - b.number)[0];

  return {
    checkedAt: `${localTime(now)} ${timeZone(now)}`.trim(),
    notFound,
    mainCheckout,
    pullRequests,
    worktrees,
    milestones:
      milestones?.map(({ title, open, dueOn, description }) => ({
        title,
        ...(title === current?.title ? { current: true } : {}),
        open,
        dueOn: dueOn?.slice(0, 10) ?? null,
        conditions: description,
      })) ?? null,
    issues: openIssues,
    overlaps:
      openIssues && files
        ? overlaps(new Map(openIssues.map(({ number, files }) => [number, files ?? []])), changedBy)
        : null,
  };
}

/** @param {string} text */
const lineCount = (text) => (text === '' ? 0 : text.split('\n').length);

/**
 * The files more than one issue is about: a hint for doing them together, or not side by side.
 * @param {Map<number, string[]>} mentioned files each open issue mentions
 * @param {Map<number, string[]>} changed files each worktree changes, by its main issue
 */
export function overlaps(mentioned, changed) {
  /** @type {Map<string, { mentionedBy: number[], changedBy: number[] }>} */
  const byFile = new Map();
  /** @param {string} file */
  const entry = (file) => {
    const known = byFile.get(file) ?? { mentionedBy: [], changedBy: [] };
    byFile.set(file, known);
    return known;
  };
  for (const [issue, files] of mentioned)
    for (const file of files) entry(file).mentionedBy.push(issue);
  for (const [issue, files] of changed) for (const file of files) entry(file).changedBy.push(issue);
  return [...byFile]
    .filter(([, { mentionedBy, changedBy }]) => new Set([...mentionedBy, ...changedBy]).size > 1)
    .sort(([a], [b]) => (a < b ? -1 : 1))
    .map(([file, { mentionedBy, changedBy }]) => ({
      file,
      ...(mentionedBy.length > 0 ? { mentionedBy } : {}),
      ...(changedBy.length > 0 ? { changedBy } : {}),
    }));
}

/**
 * GitHub answers in UTC; everything is printed in local time, so it can be compared with checkedAt.
 * @param {Date | string} time
 * @returns {string} e.g. `2026-12-24 15:04:05`
 */
const localTime = (time) => new Date(time).toLocaleString('sv-SE');

/** @param {Date} date e.g. `GMT+9` */
const timeZone = (date) =>
  new Intl.DateTimeFormat('en-US', { timeZoneName: 'shortOffset' })
    .formatToParts(date)
    .find((part) => part.type === 'timeZoneName')?.value ?? '';

/**
 * JSON with one line per list entry: half the size of the indented form, and still easy to read.
 * @param {Record<string, unknown>} report
 */
export function format(report) {
  const fields = Object.entries(report).map(([key, value]) => {
    const text =
      Array.isArray(value) && value.length > 0
        ? `[\n${value.map((entry) => `  ${JSON.stringify(entry)}`).join(',\n')}\n ]`
        : JSON.stringify(value);
    return ` ${JSON.stringify(key)}: ${text}`;
  });
  return `{\n${fields.join(',\n')}\n}`;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    console.log(format(collectStatus({ cwd: process.cwd() })));
  } catch (error) {
    if (!(error instanceof WorkspaceError)) throw error;
    console.error(error.message);
    process.exitCode = 1;
  }
}
