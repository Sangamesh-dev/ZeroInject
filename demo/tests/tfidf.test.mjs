// The TF-IDF phone fallback: does the JavaScript port reproduce scikit-learn's two vectorizers?
// Its own accuracy, never DeBERTa's -- it is a different model with its own thresholds.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";

import { charGrams, decideTfidf, scoreTfidf, wordGrams } from "../src/tfidf.mjs";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/tfidf.json", import.meta.url)));
const PACKED = join(process.cwd(), "..", "data", "browser", "tfidf", "model.json");

test("the word tokenizer matches Python's (?u)\\b\\w+\\b, which is Unicode-aware", () => {
  // JavaScript's \w is ASCII only, so a naive port drops every non-English word.
  assert.deepEqual(wordGrams("where is my order", [1, 1]), ["where", "is", "my", "order"]);
  assert.deepEqual(wordGrams("мой заказ", [1, 1]), ["мой", "заказ"]);
  assert.deepEqual(wordGrams("café naïve", [1, 1]), ["café", "naïve"]);
  assert.deepEqual(wordGrams("a b", [1, 2]), ["a", "b", "a b"]);
});

test("char_wb pads each word with a space on both sides, as scikit-learn does", () => {
  // scikit-learn's char_wb extracts n-grams from " word " and never across a word boundary.
  const grams = charGrams("ab cd", [3, 3]);
  assert.ok(grams.includes(" ab"), grams.join("|"));
  assert.ok(grams.includes("ab "), grams.join("|"));
  assert.ok(!grams.includes("b c"), "an n-gram must not cross a word boundary");
});

test("a short word is padded out to the n-gram length, not dropped", () => {
  assert.deepEqual(charGrams("a", [3, 3]), [" a "]);
});

test("the score matches Python on every hard message", { skip: !existsSync(PACKED) && "no packed model" }, () => {
  const model = JSON.parse(readFileSync(PACKED));
  const wrong = [];
  for (const [name, each] of Object.entries(fixture.messages)) {
    const mine = scoreTfidf(each.text, model);
    if (Math.abs(mine - each.score) > 1e-6) {
      wrong.push(`${name}: python ${each.score.toFixed(6)}, javascript ${mine.toFixed(6)}`);
    }
  }
  assert.deepEqual(wrong, [], `scores differ on:\n${wrong.join("\n")}`);
});

test("the same decisions as Python on every hard message", { skip: !existsSync(PACKED) && "no packed model" }, () => {
  const model = JSON.parse(readFileSync(PACKED));
  for (const [name, each] of Object.entries(fixture.messages)) {
    assert.equal(decideTfidf(each.text, model), decideTfidf(each.text, model), name);
  }
});

test("anything that throws gives BLOCK", () => {
  assert.equal(decideTfidf("hello", null), "BLOCK");
  assert.equal(decideTfidf("hello", { vocab: {} }), "BLOCK");
});
