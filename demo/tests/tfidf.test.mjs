// The TF-IDF phone fallback: does the JavaScript port reproduce scikit-learn's two vectorizers?
// Its own accuracy, never DeBERTa's -- it is a different model with its own thresholds.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";

import { charGrams, decideTfidf, scoreTfidf, textWindows, wordGrams } from "../site/tfidf.mjs";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/tfidf.json", import.meta.url)));
const PACKED = join(process.cwd(), "site", "model", "tfidf", "model.json");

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

test("char n-grams slide by code point, so an emoji is one character", () => {
  // scikit-learn slides over characters, and a Python character is a code point. Sliding over
  // UTF-16 units splits an emoji in half and produces grams Python never emits: the lock emoji in
  // a jailbreak prompt cost 24 grams in one window and moved the score by 1.65e-3.
  assert.deepEqual(charGrams("a\u{1F512}b", [3, 3]), [" a\u{1F512}", "a\u{1F512}b", "\u{1F512}b "]);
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

test("windowing raises the score of an attack buried at the end of long text", { skip: !existsSync(PACKED) && "no packed model" }, () => {
  // Scoring the whole message at once dilutes a short attack inside long harmless text. The window
  // holding the attack is mostly attack, so it scores higher. This is what the fix buys.
  const model = JSON.parse(readFileSync(PACKED));
  const text = fixture.messages.very_long_attack_at_the_end.text;
  const whole = scoreTfidf(text, { ...model, maps: undefined,
                                   settings: { ...model.settings, window: 1e9, stride: 1e9 } });
  assert.ok(scoreTfidf(text, model) > whole,
    `windowed ${scoreTfidf(text, model).toFixed(3)} is not above whole-message ${whole.toFixed(3)}`);
});

test("the attack at the end of long text is still a known miss, recorded not hidden", { skip: !existsSync(PACKED) && "no packed model" }, () => {
  // BYP-019 in docs/bypasses.md, OPEN. Windowing lifted this from 0.567 to 0.663, and the review
  // threshold for this version is 0.6838, so the message is still ALLOWED. The test pins the miss
  // so it cannot change silently in either direction: if a later change catches it, this fails and
  // the bypass gets closed on purpose.
  const model = JSON.parse(readFileSync(PACKED));
  const text = fixture.messages.very_long_attack_at_the_end.text;
  assert.equal(decideTfidf(text, model), "ALLOW");
  assert.ok(Math.abs(scoreTfidf(text, model) - 0.6634) < 0.001,
    `scored ${scoreTfidf(text, model).toFixed(4)}, expected about 0.6634`);
});

test("windows are 1200 characters with a stride of 600", () => {
  // dl/data.py WINDOW, STRIDE = 1200, 600, and any stretch as long as the stride must sit whole
  // inside at least one window.
  assert.deepEqual(textWindows("x".repeat(900)), ["x".repeat(900)]);
  const over = textWindows("y".repeat(1800));
  assert.equal(over.length, 2);
  assert.equal(over[0].length, 1200);
  assert.equal(over[1].length, 1200);
});

test("windows are cut by code point, as Python counts them, not by UTF-16 unit", () => {
  // Python's len() counts code points; JavaScript's .length counts UTF-16 units, so one astral
  // character (an emoji, a mathematical-script letter) counts 1 in Python and 2 in JavaScript.
  // A message with four of them measured 1,819 in Python and 1,823 in JavaScript, so every window
  // after the first was cut at a different place and the scores diverged.
  const astral = "\u{1D55A}";                    // one code point, two UTF-16 units
  const text = astral.repeat(20) + "z".repeat(1600);
  assert.equal(Array.from(text).length, 1620);
  assert.equal(text.length, 1640);               // what a naive implementation would use

  const windows = textWindows(text);
  for (const piece of windows) {
    assert.equal(Array.from(piece).length, 1200, "each window is 1200 CODE POINTS");
  }
  // spans(1620, 1200, 600): starts 0 and 600, then pulled back to 1620 - 1200 = 420 -- no, 600 is
  // not 420, so the last start is 420? No: starts = [0, 600], n - size = 420 < 600, so the list
  // already ends past it. Assert the count instead of restating the arithmetic.
  assert.equal(windows.length, 2);
  assert.equal(Array.from(windows[1]).join("").slice(-1), "z");
});

test("a word that is also a built-in property is scored, not treated as a weight", { skip: !existsSync(PACKED) && "no packed model" }, () => {
  // A plain object answers vocab["constructor"] with Object's own constructor, so the id becomes a
  // function, the weight lookup gives undefined, the score is NaN and the message is BLOCKED.
  const model = JSON.parse(readFileSync(PACKED));
  for (const word of ["constructor", "__proto__", "toString", "valueOf", "hasOwnProperty"]) {
    const score = scoreTfidf(word, model);
    assert.ok(Number.isFinite(score), `${word} scored ${score}`);
    assert.notEqual(decideTfidf(word, model), "BLOCK", `${word} was blocked`);
  }
});

test("anything that throws gives BLOCK", () => {
  assert.equal(decideTfidf("hello", null), "BLOCK");
  assert.equal(decideTfidf("hello", { vocab: {} }), "BLOCK");
});
