// @ts-check
// Lints .github/workflows with actionlint as part of `npm run verify`.
//
// actionlint is not an npm package: install it locally with
//   winget install --id rhysd.actionlint --exact
// CI always runs it (Docker image pinned in ci.yml), so a machine without it only gets a warning.
// Without shellcheck on PATH, actionlint skips checking `run:` scripts; CI's image includes it.
import { spawnSync } from 'node:child_process';

/** @param {string} command */
function isInstalled(command) {
  const result = spawnSync(command, ['--version'], { stdio: 'ignore' });
  return !result.error;
}

if (!isInstalled('actionlint')) {
  console.warn('WARN actionlint is not installed; workflows are only checked in CI.');
  process.exit(0);
}
if (!isInstalled('shellcheck')) {
  console.warn('WARN shellcheck is not installed; run: scripts are only checked in CI.');
}
const result = spawnSync('actionlint', [], { stdio: 'inherit' });
process.exit(result.status ?? 1);
