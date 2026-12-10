// @ts-check
// Points Git at the hooks versioned in .githooks (they refuse commits on main and pushes to main).
//
//   node scripts/git-hooks.mjs install   run by `npm ci` / `npm install` through the `prepare` script
//   node scripts/git-hooks.mjs check     part of `npm run verify`
//
// `core.hooksPath` lives in the repository's shared config, so one install covers the primary
// checkout and every worktree. The path is relative: each worktree runs the hooks of the commit it
// has checked out, and a branch from before the hooks existed simply runs none.
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const HOOKS_PATH = '.githooks';
export const HOOKS = ['pre-commit', 'pre-merge-commit', 'pre-push'];

/**
 * @param {string} cwd
 * @param {string[]} args
 * @returns {{ ok: boolean, stdout: string }}
 */
function git(cwd, args) {
  const result = spawnSync('git', args, { cwd, encoding: 'utf8' });
  return { ok: result.status === 0, stdout: (result.stdout ?? '').trim() };
}

/**
 * @param {string} cwd
 * @returns {string | undefined} the top-level directory of the work tree, if `cwd` is inside one
 */
function workTreeRoot(cwd) {
  const result = git(cwd, ['rev-parse', '--show-toplevel']);
  return result.ok && result.stdout ? result.stdout : undefined;
}

/**
 * @param {string} cwd
 * @returns {{ ok: boolean, message: string }}
 */
export function installHooks(cwd) {
  // npm also runs `prepare` where there is no repository (an extracted archive): nothing to do.
  const root = workTreeRoot(cwd);
  if (!root) return { ok: true, message: 'Not a Git work tree; hooks not installed.' };
  // The repository found may be an unrelated one that merely contains this project (a vendored
  // copy without its own .git): never repoint the hooks of a repository that has no .githooks.
  if (!existsSync(join(root, HOOKS_PATH))) {
    return { ok: true, message: `No ${HOOKS_PATH} directory in ${root}; hooks not installed.` };
  }
  const result = git(cwd, ['config', 'core.hooksPath', HOOKS_PATH]);
  return result.ok
    ? { ok: true, message: `Git hooks enabled (core.hooksPath = ${HOOKS_PATH}).` }
    : { ok: false, message: 'ERROR could not set core.hooksPath.' };
}

/**
 * @param {string} cwd
 * @returns {{ ok: boolean, message: string }}
 */
export function checkHooks(cwd) {
  const root = workTreeRoot(cwd);
  if (!root) return { ok: false, message: 'ERROR not inside a Git work tree.' };
  const configured = git(cwd, ['config', '--get', 'core.hooksPath']).stdout;
  if (configured !== HOOKS_PATH) {
    return {
      ok: false,
      message: `ERROR Git hooks are not enabled (core.hooksPath is "${configured}", expected "${HOOKS_PATH}"). Run npm ci, or node scripts/git-hooks.mjs install.`,
    };
  }
  const missing = HOOKS.filter((hook) => !existsSync(join(root, HOOKS_PATH, hook)));
  if (missing.length > 0) {
    return {
      ok: false,
      message: `ERROR missing hook files in ${HOOKS_PATH}: ${missing.join(', ')}`,
    };
  }
  return { ok: true, message: `Git hooks are enabled: ${HOOKS.join(', ')}.` };
}

function main() {
  const mode = process.argv[2];
  if (mode !== 'install' && mode !== 'check') {
    console.error('Usage: node scripts/git-hooks.mjs <install|check>');
    process.exitCode = 2;
    return;
  }
  const result = mode === 'install' ? installHooks(process.cwd()) : checkHooks(process.cwd());
  (result.ok ? console.log : console.error)(result.message);
  process.exitCode = result.ok ? 0 : 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
