// Does the JavaScript port agree with Python on EVERY test message, not just 19?
// Compares both the score and the decision. Reads the file tools.browser_tfidf_parity writes.
import { createReadStream, readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { decideTfidf, scoreTfidf } from "../site/tfidf.mjs";

const file = process.argv[2];
if (!file) throw new Error("usage: node tests/tfidf-parity.mjs <tfidf_parity.jsonl>");
const model = JSON.parse(readFileSync(new URL("../site/model/tfidf/model.json", import.meta.url)));

let checked = 0;
const scoresDiffer = [];
const actionsDiffer = [];
let worst = 0;
const lines = createInterface({ input: createReadStream(file, "utf-8"), crlfDelay: Infinity });
for await (const line of lines) {
  if (!line.trim()) continue;
  const each = JSON.parse(line);
  const score = scoreTfidf(each.text, model);
  const action = decideTfidf(each.text, model);
  checked += 1;
  const gap = Math.abs(score - each.score);
  worst = Math.max(worst, gap);
  if (gap > 1e-6) scoresDiffer.push({ ...each, mine: score, gap });
  if (action !== each.action) actionsDiffer.push({ ...each, mine: action });
}

console.log(`checked ${checked} messages`);
console.log(`largest score difference: ${worst.toExponential(2)}`);
console.log(`scores differing by more than 1e-6: ${scoresDiffer.length}`);
console.log(`decisions differing: ${actionsDiffer.length}`);
for (const each of scoresDiffer.slice(0, 20)) {
  console.log(`  score  ${each.name}: python ${each.score.toFixed(6)}, javascript ` +
    `${each.mine.toFixed(6)} (gap ${each.gap.toExponential(2)}, ` +
    `${Array.from(each.text).length} code points)`);
}
for (const each of actionsDiffer.slice(0, 20)) {
  console.log(`  action ${each.name}: python ${each.action} ${each.score.toFixed(6)}, ` +
    `javascript ${each.mine}`);
}
process.exit(scoresDiffer.length === 0 && actionsDiffer.length === 0 ? 0 : 1);
