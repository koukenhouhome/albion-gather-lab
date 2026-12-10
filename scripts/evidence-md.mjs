// @ts-check
// Markdown helpers for the before/after comparison in a pull request (Wakarito ADR 0032, adopted by ADR 0003).
//
//   node scripts/evidence-md.mjs compare <scene>... [--evidence <dir>] [--body-dir <dir>]
//       prints a "#### 对比 N" block per scene, before above after (stdout), and the --attach
//       arguments for gh (stderr).
//       Screenshots are read from <evidence>/before/<scene>.png and <evidence>/after/<scene>.png
//       (default .work/evidence); image paths are written relative to <body-dir>, the directory
//       of the body file passed to gh (default .work/drafts), because gh resolves them from there.
//   node scripts/evidence-md.mjs link <body file>
//       rewrites the file in place so that every uploaded image opens the original when clicked:
//       ![说明](https://github.com/user-attachments/assets/…) → [![说明](地址)](地址).
//       Images that are already links are left alone, so running it twice changes nothing.
//
// The screenshots themselves are taken by hand or by a project script; files are named <scene>.png.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { isAbsolute, join, relative, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const SIDES = /** @type {const} */ ([
  ['before', '修改前'],
  ['after', '修改后'],
]);

/**
 * @param {string} from
 * @param {string} to
 */
const relativePath = (from, to) => {
  const raw = relative(from, to);
  // On Windows a path on another drive has no relative form; gh could not resolve it either.
  if (isAbsolute(raw)) throw new Error(`截图和正文要在同一个盘上：${to}`);
  const path = raw.replace(/\\/g, '/');
  return path.startsWith('./') || path.startsWith('../') ? path : `./${path}`;
};

/**
 * Builds the comparison blocks. Placeholders in full-width parentheses are for the author to
 * replace: one sentence per side, and the acceptance criteria the comparison proves.
 * @param {{
 *   scenes: string[],
 *   evidenceDir: string,
 *   bodyDir: string,
 *   exists?: (path: string) => boolean,
 * }} options
 * @returns {{ markdown: string, attach: string[] }} `attach` are the paths to pass to gh's
 *   --attach, relative to the body directory (run gh there)
 */
export function compareMarkdown({ scenes, evidenceDir, bodyDir, exists = existsSync }) {
  const blocks = [];
  const attach = [];
  for (const [index, scene] of scenes.entries()) {
    const lines = [`#### 对比 ${index + 1}：${scene}（标准 N）`, ''];
    for (const [side, label] of SIDES) {
      const file = join(evidenceDir, side, `${scene}.png`);
      if (exists(file)) {
        const path = relativePath(bodyDir, file);
        lines.push(`${label}：（一句说明）`, '', `![${label}：（说明）](${path})`, '');
        attach.push(path);
      } else {
        lines.push(`${label}：无（没有这张截图：${scene}.png）`, '');
      }
    }
    blocks.push(lines.join('\n').trimEnd());
  }
  return { markdown: blocks.join('\n\n'), attach };
}

const ATTACHMENT = String.raw`https://github\.com/user-attachments/assets/[A-Za-z0-9-]+`;
// An image of an uploaded attachment that is not already the text of a link: the lookbehind
// rejects "[![", the lookahead rejects images followed by "](…)".
const BARE_IMAGE = new RegExp(String.raw`(?<!\[)!\[([^\]]*)\]\((${ATTACHMENT})\)(?!\]\()`, 'g');

/**
 * Wraps every uploaded image in a link to itself, so a click opens the full-size original.
 * @param {string} text
 */
export function linkImages(text) {
  return text.replace(BARE_IMAGE, (_image, alt, url) => `[![${alt}](${url})](${url})`);
}

const USAGE = `Usage:
  node scripts/evidence-md.mjs compare <scene>... [--evidence <dir>] [--body-dir <dir>]
  node scripts/evidence-md.mjs link <body file>`;

/**
 * @param {string[]} args
 * @returns {{ scenes: string[], evidenceDir: string, bodyDir: string }}
 */
export function parseCompareArgs(args) {
  let evidenceDir = '.work/evidence';
  let bodyDir = '.work/drafts';
  const scenes = [];
  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index] ?? '';
    if (arg === '--evidence' || arg === '--body-dir') {
      const value = args[index + 1];
      if (!value) throw new Error(`${arg} 后面要写目录`);
      if (arg === '--evidence') evidenceDir = value;
      else bodyDir = value;
      index += 1;
    } else {
      scenes.push(arg);
    }
  }
  if (scenes.length === 0) throw new Error(USAGE);
  return { scenes, evidenceDir: resolve(evidenceDir), bodyDir: resolve(bodyDir) };
}

function main() {
  const [command, ...args] = process.argv.slice(2);
  try {
    if (command === 'compare') {
      const { markdown, attach } = compareMarkdown(parseCompareArgs(args));
      // The fragment goes to stdout, ready to redirect into the body; the gh arguments to stderr.
      console.log(markdown);
      const flags = attach.map((path) => `--attach '${path}'`).join(' ');
      console.error(`gh 参数（在正文文件所在的目录运行 gh）：${flags}`);
    } else if (command === 'link' && args[0]) {
      const file = args[0];
      writeFileSync(file, linkImages(readFileSync(file, 'utf8')));
    } else {
      console.error(USAGE);
      process.exitCode = 2;
    }
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
