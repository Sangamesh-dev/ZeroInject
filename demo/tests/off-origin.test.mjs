// The demo promises to score in your browser and send nothing anywhere. What keeps that promise
// honest is that the page asks for no file from another host: no font, no script, no beacon.
//
// The check this tests replaced a grep for (src|href)="http, which failed the build over the four
// ordinary GitHub links in the About section. A link the visitor may choose to follow is not a
// request the page makes. The rule is what the BROWSER LOADS without being asked.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { offOrigin, SITE } from "../tools/off-origin.mjs";

const found = (name, text) => offOrigin(name, text).map((f) => f.url);

test("an outside script is rejected", () => {
  assert.deepEqual(found("a.html", '<script src="https://cdn.example.com/x.js"></script>'),
    ["https://cdn.example.com/x.js"]);
});

test("an outside image is rejected", () => {
  assert.deepEqual(found("a.html", '<img src="http://images.example.com/hero.png" alt="" />'),
    ["http://images.example.com/hero.png"]);
  assert.deepEqual(found("a.html", '<img srcset="https://images.example.com/2x.png 2x" alt="" />'),
    ["https://images.example.com/2x.png"]);
});

test("an outside stylesheet is rejected", () => {
  assert.deepEqual(found("a.html", '<link rel="stylesheet" href="https://cdn.example.com/a.css" />'),
    ["https://cdn.example.com/a.css"]);
});

test("an outside font is rejected, through CSS url() and through @import", () => {
  assert.deepEqual(found("a.css", "@font-face { src: url(https://fonts.example.com/x.woff2); }"),
    ["https://fonts.example.com/x.woff2"]);
  assert.deepEqual(found("a.css", '@import url("https://fonts.example.com/face.css");'),
    ["https://fonts.example.com/face.css"]);
  assert.deepEqual(found("a.css", "@import 'https://fonts.example.com/bare.css';"),
    ["https://fonts.example.com/bare.css"]);
});

test("an outside fetch is rejected", () => {
  assert.deepEqual(found("a.mjs", 'await fetch("https://api.example.com/score");'),
    ["https://api.example.com/score"]);
});

test("an outside import is rejected, static, dynamic and bare", () => {
  assert.deepEqual(found("a.mjs", 'import { score } from "https://esm.example.com/m.js";'),
    ["https://esm.example.com/m.js"]);
  assert.deepEqual(found("a.mjs", 'const m = await import("https://esm.example.com/late.js");'),
    ["https://esm.example.com/late.js"]);
  assert.deepEqual(found("a.mjs", 'import "https://esm.example.com/side.js";'),
    ["https://esm.example.com/side.js"]);
});

test("a tag split over several lines is still rejected", () => {
  const html = `<script
      defer
      src="https://cdn.example.com/split.js"
      crossorigin
    ></script>`;
  assert.deepEqual(found("a.html", html), ["https://cdn.example.com/split.js"]);

  const link = `<link
      rel="stylesheet"
      href="https://cdn.example.com/split.css"
    />`;
  assert.deepEqual(found("a.html", link), ["https://cdn.example.com/split.css"]);
});

test("an import split over several lines is still rejected", () => {
  const js = `import {
      score,
      decide,
    } from "https://esm.example.com/multi.js";`;
  assert.deepEqual(found("a.mjs", js), ["https://esm.example.com/multi.js"]);
});

test("an unquoted address is rejected", () => {
  // HTML allows src=https://x with no quotes, and a checker that only reads quoted values would
  // wave it through.
  assert.deepEqual(found("a.html", "<script src=https://cdn.example.com/bare.js></script>"),
    ["https://cdn.example.com/bare.js"]);
  assert.deepEqual(found("a.html", "<img src=//cdn.example.com/bare.png alt=x />"),
    ["//cdn.example.com/bare.png"]);
  assert.deepEqual(found("a.html", "<link rel=stylesheet href=https://cdn.example.com/bare.css>"),
    ["https://cdn.example.com/bare.css"]);
  assert.deepEqual(found("a.html", "<script\n  defer\n  src=https://cdn.example.com/split.js\n></script>"),
    ["https://cdn.example.com/split.js"]);
  // An unquoted link is still only a link.
  assert.deepEqual(found("a.html", "<a href=https://github.com/owner/repo>code</a>"), []);
  assert.deepEqual(found("a.html", "<img src=./mark.svg alt=x />"), []);
});

test("a protocol-relative address is rejected", () => {
  assert.deepEqual(found("a.html", '<script src="//cdn.example.com/x.js"></script>'),
    ["//cdn.example.com/x.js"]);
});

test("an ordinary link is allowed", () => {
  assert.deepEqual(found("a.html", '<a href="https://github.com/owner/repo">the code</a>'), []);
  assert.deepEqual(
    found("a.html", '<a\n  href="https://github.com/owner/repo/issues/new"\n  target="_blank"\n>Report</a>'),
    []);
});

test("the page's own files, data URLs and anchors are allowed", () => {
  assert.deepEqual(found("a.html", '<script type="module" src="./app.mjs"></script>'), []);
  assert.deepEqual(found("a.html", '<link rel="icon" href="./favicon.svg" />'), []);
  assert.deepEqual(found("a.html", '<img src="data:image/gif;base64,R0lGOD" alt="" />'), []);
  assert.deepEqual(found("a.css", "background: url(./mark.svg);"), []);
  assert.deepEqual(found("a.mjs", 'await fetch("./model/tfidf/model.json");'), []);
  assert.deepEqual(found("a.mjs", 'import { scoreTfidf } from "./tfidf.mjs";'), []);
});

test("prose that reads like code is not mistaken for a load", () => {
  // `from "..."` only means an import inside a script. In running text it is just words.
  assert.deepEqual(found("a.html", '<p>Recorded from "https://example.com" last year</p>'), []);
  // Inside a script block it is an import again.
  assert.deepEqual(
    found("a.html", '<script type="module">import x from "https://esm.example.com/y.js";</script>'),
    ["https://esm.example.com/y.js"]);
});

test("it reports where the problem is", () => {
  const html = '<p>one</p>\n<p>two</p>\n<script src="https://cdn.example.com/x.js"></script>';
  const [first] = offOrigin("index.html", html);
  assert.equal(first.line, 3);
  assert.equal(first.what, "script src");
  assert.equal(first.file, "index.html");
});

test("an address named in a meta tag is not a load", () => {
  // Open Graph and Twitter cards have to carry the site's full public address. The browser never
  // fetches them; the crawler does, from its own machine.
  const tags = [
    '<meta property="og:image" content="https://example.com/social-preview.png" />',
    '<meta property="og:url" content="https://example.com/" />',
    '<meta name="twitter:image" content="https://example.com/social-preview.png" />',
  ].join("\n");
  assert.deepEqual(found("a.html", tags), []);
});

test("the site that ships asks for nothing off its own origin", () => {
  const findings = [];
  for (const name of ["index.html", "app.mjs", "styles.css", "tfidf.mjs"]) {
    findings.push(...offOrigin(name, readFileSync(join(SITE, name), "utf8")));
  }
  assert.deepEqual(findings.map((f) => `${f.file}:${f.line} ${f.url}`), []);
});
