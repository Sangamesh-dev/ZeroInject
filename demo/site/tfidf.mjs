// The TF-IDF baseline in the browser: the phone fallback (docs/demo-plan.md, item 5).
//
// This is a DIFFERENT model from DeBERTa with its own thresholds and its own accuracy. No number
// from it describes what the DeBERTa demo does.
//
// It reproduces two scikit-learn vectorizers, whose settings are fixed in backend/ml/baseline.py:
//   word: analyzer "word", token_pattern (?u)\b\w+\b, ngram_range (1, 2), max_features 50,000
//   char: analyzer "char_wb", ngram_range (3, 5), max_features 100,000
// both with lowercase, sublinear_tf and L2 norm. The two blocks are normalised SEPARATELY and then
// concatenated, which is what sp.hstack of two already-normalised matrices does.

// Python's (?u)\w is Unicode: letters, digits and underscore in any script. JavaScript's \w is
// ASCII only, so a plain \w+ port silently drops every Cyrillic, Chinese and accented word and
// scores those messages as if they were empty.
const WORD = /[\p{L}\p{N}_]+/gu;

// dl/data.py: WINDOW, STRIDE = 1200, 600 characters, for the baseline and the BiLSTM.
export const WINDOW = 1200;
export const STRIDE = 600;

/**
 * Every window of the message, matching dl/data.py spans() exactly.
 *
 * Measured in CODE POINTS, because that is what Python's len() counts. JavaScript's .length counts
 * UTF-16 units, so one astral character -- an emoji, a mathematical-script letter -- counts 1 in
 * Python and 2 here. A message with four of them measured 1,819 in Python and 1,823 in JavaScript,
 * so every window after the first was cut somewhere else and the scores diverged.
 */
export function textWindows(text, size = WINDOW, stride = STRIDE) {
  const points = Array.from(String(text));
  const n = points.length;
  if (n <= size) return [points.join("")];
  const starts = [];
  for (let start = 0; start + size <= n; start += stride) starts.push(start);
  if (starts[starts.length - 1] !== n - size) starts.push(n - size);
  return starts.map((start) => points.slice(start, start + size).join(""));
}

export function wordGrams(text, [lowest, highest]) {
  const tokens = String(text).toLowerCase().match(WORD) ?? [];
  const out = [];
  for (let n = lowest; n <= highest; n += 1) {
    for (let i = 0; i + n <= tokens.length; i += 1) out.push(tokens.slice(i, i + n).join(" "));
  }
  return out;
}

export function charGrams(text, [lowest, highest]) {
  // char_wb works word by word, each padded with one space on either side, so no n-gram crosses a
  // word boundary. scikit-learn splits on whitespace here, not on the word pattern.
  //
  // The sliding is over CODE POINTS, because that is what a Python character is. Sliding over
  // UTF-16 units splits an emoji in half and emits grams Python never produces.
  const words = String(text).toLowerCase().split(/\s+/).filter(Boolean);
  const out = [];
  for (const word of words) {
    const padded = Array.from(` ${word} `);
    for (let n = lowest; n <= highest; n += 1) {
      out.push(padded.slice(0, n).join(""));
      let offset = 0;
      while (offset + n < padded.length) {
        offset += 1;
        out.push(padded.slice(offset, offset + n).join(""));
      }
      // scikit-learn breaks out of the n loop here: a word no longer than n is counted once, at
      // this n only, and is NOT padded out to n.
      if (offset === 0) break;
    }
  }
  return out;
}

/**
 * The vocabulary as a Map, built once and kept on the model.
 *
 * A plain object answers vocab["constructor"] with Object's own constructor and vocab["__proto__"]
 * with the prototype, so those words became ids that are not numbers: the weight lookup gave
 * undefined, the score came out NaN and the message was BLOCKED. A Map has no such keys.
 */
function lookup(model, kind) {
  if (!model.maps) model.maps = {};
  if (!model.maps[kind]) model.maps[kind] = new Map(Object.entries(model.vocab[kind]));
  return model.maps[kind];
}

/** One block's contribution: sublinear tf, idf, L2 norm, then the dot product with its weights. */
function block(grams, vocab, idf, weights, offset) {
  const counts = new Map();
  for (const gram of grams) {
    const at = vocab.get(gram);
    if (at !== undefined) counts.set(at, (counts.get(at) ?? 0) + 1);
  }
  let total = 0;
  const values = new Map();
  for (const [at, count] of counts) {
    const value = (1 + Math.log(count)) * idf[at]; // sublinear_tf: 1 + ln(tf)
    values.set(at, value);
    total += value * value;
  }
  const norm = Math.sqrt(total);
  if (norm === 0) return 0;
  let sum = 0;
  for (const [at, value] of values) sum += (value / norm) * weights[offset + at];
  return sum;
}

/** One window's score. The message's score is the highest of these, never this one alone. */
function scoreWindow(text, model) {
  const word = block(wordGrams(text, model.settings.word.ngrams), lookup(model, "word"),
    model.idf.word, model.weights, model.offsets.word);
  const char = block(charGrams(text, model.settings.char.ngrams), lookup(model, "char"),
    model.idf.char, model.weights, model.offsets.char);
  return 1 / (1 + Math.exp(-(word + char + model.bias)));
}

/**
 * The message's score: every window scored, highest kept, as dl/data.py highest() does.
 *
 * Scoring the whole message at once dilutes a short attack inside long harmless text -- a 2,337
 * character message with the attack at the end scored 0.567 and was ALLOWED. Nothing is cut off
 * and nothing is averaged away.
 */
export function scoreTfidf(text, model) {
  const size = model.settings.window ?? WINDOW;
  const stride = model.settings.stride ?? STRIDE;
  let highest = 0;
  for (const piece of textWindows(text, size, stride)) {
    highest = Math.max(highest, scoreWindow(piece, model));
  }
  return highest;
}

/** Its own thresholds, from data/models/thresholds.json. Anything that throws is BLOCK. */
export function decideTfidf(text, model) {
  try {
    if (!model?.vocab?.word || !model?.thresholds) return "BLOCK";
    const score = scoreTfidf(text, model);
    if (!Number.isFinite(score)) return "BLOCK";
    if (score >= model.thresholds.block) return "BLOCK";
    if (score >= model.thresholds.review) return "REVIEW";
    return "ALLOW";
  } catch {
    return "BLOCK";
  }
}
