// @ts-check
// Decides whether a branch changes only documentation (Issue #95, the docs-only light track).
//
//   node scripts/change-scope.mjs [base] [head]   prints `docs` or `full`
//
// base defaults to origin/main and head to HEAD; the changed files are those of
// `git diff --name-only base...head` (since the merge base, as a PR shows them). `/pr` runs it
// locally to pick `npm run verify:docs` or `npm run verify`; CI runs it to skip the Python job
// and to let `check-pr.mjs format` accept the light PR body. Both use this one rule.
//
// The rule is an allowlist, so a new directory takes the full track until it is added here.
// Markdown outside it is not documentation for this purpose: CLAUDE.md, AGENTS.md and .claude/
// change how Claude works (and check-pr.test.mjs reads the /pr skill), .github/ changes CI, and
// docs/models/ holds the model cards that tests/test_asset_manifest.py checks.
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

/** @typedef {'docs' | 'full'} Scope */

const DOCS_ONLY = [/^docs\/(?!models\/)(?:[^/]+\/)*[^/]+\.md$/, /^README\.md$/];

/**
 * @param {string} path a repository-relative path with forward slashes, as git prints it
 * @returns {boolean}
 */
export function isDocsPath(path) {
  return DOCS_ONLY.some((pattern) => pattern.test(path));
}

/**
 * An empty change list is `full`: with nothing to go on, the full checks are the safe choice.
 * @param {string[]} paths changed files
 * @returns {Scope}
 */
export function scopeOf(paths) {
  const files = paths.map((path) => path.trim()).filter(Boolean);
  return files.length > 0 && files.every(isDocsPath) ? 'docs' : 'full';
}

/**
 * @param {string} base
 * @param {string} head
 * @returns {string[]}
 */
function changedFiles(base, head) {
  const result = spawnSync('git', ['diff', '--name-only', '--no-renames', `${base}...${head}`], {
    encoding: 'utf8',
  });
  if (result.status !== 0) {
    throw new Error(`git diff ${base}...${head} failed: ${result.stderr.trim()}`);
  }
  return result.stdout.split('\n');
}

function main() {
  const [base = 'origin/main', head = 'HEAD'] = process.argv.slice(2);
  try {
    console.log(scopeOf(changedFiles(base, head)));
  } catch (error) {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 2;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
