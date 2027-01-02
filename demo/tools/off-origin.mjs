// Does the site ask for anything off its own origin?
//
// The demo's whole claim is that your message is scored in your browser and sent nowhere. A font
// from a font host, a script from a CDN or a one-pixel image would quietly break that, so the
// build refuses to publish a site that loads anything from another host.
//
// The rule is what the BROWSER LOADS on its own: src on any tag, href on a <link>, CSS url() and
// @import, and fetch() or import() with an absolute address. An ordinary <a href> is not a load --
// it is somewhere the visitor may choose to go -- and the About section links to GitHub on
// purpose. srcset and poster are in the list for the same reason src is: the browser fetches them
// without being asked.
//
// Run it as: node tools/off-origin.mjs site
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, extname, join, relative } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const SITE = join(dirname(fileURLToPath(import.meta.url)), "..", "site");

/** http://host, https://host, or //host. Anything relative, or a data: URL, stays on the page. */
const ABSOLUTE = /^(?:https?:)?\/\//i;

/** One tag, however many lines it is spread over, with its attributes kept whole. */
const TAG = /<([a-zA-Z][\w-]*)((?:[^>"']|"[^"]*"|'[^']*')*)>/g;
// HTML does not require quotes: src=https://x is valid, and a pattern that insisted on them
// would wave exactly the address this check exists to catch straight through.
const ATTR = /([\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))/g;
const LOADS = new Set(["src", "srcset", "poster"]);

const BLOCK = (tag) => new RegExp(`<${tag}\\b[^>]*>([\\s\\S]*?)</${tag}\\s*>`, "gi");

const CSS = [
  ["css url()", /url\(\s*(?:"([^"]*)"|'([^']*)'|([^)'"\s]+))\s*\)/gi],
  ["css @import", /@import\s+(?:url\(\s*)?(?:"([^"]*)"|'([^']*)')/gi],
];

const JS = [
  ["fetch()", /\bfetch\s*\(\s*(?:"([^"]*)"|'([^']*)'|`([^`]*)`)/g],
  ["import()", /\bimport\s*\(\s*(?:"([^"]*)"|'([^']*)'|`([^`]*)`)/g],
  // `from "x"` only means an import or a re-export, whatever shape the statement is spread into.
  ["import", /\bfrom\s*(?:"([^"]*)"|'([^']*)'|`([^`]*)`)/g],
  ["import", /\bimport\s+(?:"([^"]*)"|'([^']*)'|`([^`]*)`)/g],
];

const lineOf = (text, index) => text.slice(0, index).split("\n").length;

function byPattern(patterns, text, file, offset, whole) {
  const found = [];
  for (const [what, pattern] of patterns) {
    pattern.lastIndex = 0;
    for (let hit; (hit = pattern.exec(text)); ) {
      const url = hit[1] ?? hit[2] ?? hit[3] ?? "";
      if (ABSOLUTE.test(url)) {
        found.push({ file, line: lineOf(whole, offset + hit.index), what, url });
      }
    }
  }
  return found;
}

function inBlocks(tag, patterns, text, file) {
  const found = [];
  const blocks = BLOCK(tag);
  for (let hit; (hit = blocks.exec(text)); ) {
    const start = hit.index + hit[0].indexOf(hit[1]);
    found.push(...byPattern(patterns, hit[1], file, start, text));
  }
  return found;
}

function inTags(text, file) {
  const found = [];
  TAG.lastIndex = 0;
  for (let tag; (tag = TAG.exec(text)); ) {
    const name = tag[1].toLowerCase();
    ATTR.lastIndex = 0;
    for (let attr; (attr = ATTR.exec(tag[2])); ) {
      const key = attr[1].toLowerCase();
      const value = attr[2] ?? attr[3] ?? attr[4] ?? "";
      // srcset is a list of candidates; each one is a load.
      const urls = key === "srcset" ? value.split(",").map((c) => c.trim().split(/\s+/)[0]) : [value];
      const loads = LOADS.has(key) || (key === "href" && name === "link");
      if (!loads) continue;
      for (const url of urls) {
        if (ABSOLUTE.test(url)) {
          found.push({ file, line: lineOf(text, tag.index), what: `${name} ${key}`, url });
        }
      }
    }
  }
  return found;
}

/** `@import url("x")` answers to both CSS patterns; one load is one finding. */
function once(found) {
  const seen = new Set();
  return found.filter((f) => {
    const key = `${f.line}|${f.url}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

/**
 * Everything the file makes the browser load from another host.
 * @returns {{file: string, line: number, what: string, url: string}[]}
 */
export function offOrigin(file, text) {
  const kind = extname(file).toLowerCase();
  if (kind === ".html" || kind === ".htm") {
    return once([
      ...inTags(text, file),
      ...inBlocks("style", CSS, text, file),
      ...inBlocks("script", JS, text, file),
    ].sort((a, b) => a.line - b.line));
  }
  const byLine = (a, b) => a.line - b.line;
  if (kind === ".css") return once(byPattern(CSS, text, file, 0, text).sort(byLine));
  if (kind === ".mjs" || kind === ".js") return once(byPattern(JS, text, file, 0, text).sort(byLine));
  return [];
}

const READ = new Set([".html", ".htm", ".css", ".mjs", ".js"]);

function* walk(dir) {
  for (const entry of readdirSync(dir).sort()) {
    const path = join(dir, entry);
    if (statSync(path).isDirectory()) yield* walk(path);
    else if (READ.has(extname(entry).toLowerCase())) yield path;
  }
}

/** @returns the findings for every file under `root`. */
export function scan(root) {
  const found = [];
  for (const path of walk(root)) {
    found.push(...offOrigin(relative(root, path).split("\\").join("/"),
      readFileSync(path, "utf8")).map((f) => ({ ...f, path })));
  }
  return found;
}

// pathToFileURL, because a Windows path hand-built into a file:// URL is one slash short.
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const root = process.argv[2] ?? SITE;
  const found = scan(root);
  for (const f of found) {
    // GitHub turns this into an annotation on the offending line.
    console.log(`::error file=${f.path},line=${f.line}::${f.what} loads ${f.url} from another host`);
    console.log(`${f.file}:${f.line}  ${f.what}  ${f.url}`);
  }
  if (found.length) {
    console.log(`\n${found.length} off-origin load(s). The demo must request nothing but its own files.`);
    process.exit(1);
  }
  console.log(`no off-origin loads in ${root}`);
}
