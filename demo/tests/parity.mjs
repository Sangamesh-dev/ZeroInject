// Limit 4 in full: are the browser's tokens identical to Python's on EVERY test message?
// Reads the file tools.browser_token_parity wrote and compares id by id. Node, not the browser:
// the browser test proves Transformers.js gives the same ids there, and this proves the tokenizer
// itself agrees with Python across every message, which 19 hand-picked ones cannot.
import { createReadStream } from "node:fs";
import { createInterface } from "node:readline";
import { env, AutoTokenizer } from "@huggingface/transformers";

const file = process.argv[2];
if (!file) throw new Error("usage: node tests/parity.mjs <token_parity.jsonl>");

env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = new URL("../../data/browser/", import.meta.url).pathname.replace(/^\/(\w:)/, "$1");

const tokenizer = await AutoTokenizer.from_pretrained("source");

let checked = 0;
const differ = [];
const lines = createInterface({ input: createReadStream(file, "utf-8"), crlfDelay: Infinity });
for await (const line of lines) {
  if (!line.trim()) continue;
  const each = JSON.parse(line);
  const encoded = await tokenizer(each.text, { add_special_tokens: false });
  const mine = Array.from(encoded.input_ids.data ?? encoded.input_ids, Number);
  checked += 1;
  if (mine.length !== each.ids.length || mine.some((id, i) => id !== each.ids[i])) {
    const at = mine.findIndex((id, i) => id !== each.ids[i]);
    differ.push({ name: each.name, python: each.ids.length, javascript: mine.length, at,
                  pythonId: each.ids[at], javascriptId: mine[at],
                  text: each.text.slice(0, 80) });
  }
}

console.log(`checked ${checked} messages`);
console.log(`differ: ${differ.length}`);
for (const each of differ.slice(0, 40)) {
  console.log(`  ${each.name}: python ${each.python} ids, javascript ${each.javascript} ids, ` +
    `first difference at ${each.at} (python ${each.pythonId}, javascript ${each.javascriptId}) ` +
    `-- ${JSON.stringify(each.text)}`);
}
if (differ.length > 40) console.log(`  ... and ${differ.length - 40} more`);
process.exit(differ.length === 0 ? 0 : 1);
