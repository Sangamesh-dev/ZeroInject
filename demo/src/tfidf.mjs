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
  const words = String(text).toLowerCase().split(/\s+/).filter(Boolean);
  const out = [];
  for (const word of words) {
    const padded = ` ${word} `;
    for (let n = lowest; n <= highest; n += 1) {
      if (padded.length <= n) {
        // A word shorter than n is emitted once, padded out to exactly n, as scikit-learn does.
        if (n === lowest || padded.length > n - 1) out.push(padded.padEnd(n, " ").slice(0, n));
        continue;
      }
      for (let i = 0; i + n <= padded.length; i += 1) out.push(padded.slice(i, i + n));
    }
  }
  return out;
}

/** One block's contribution: sublinear tf, idf, L2 norm, then the dot product with its weights. */
function block(grams, vocab, idf, weights, offset) {
  const counts = new Map();
  for (const gram of grams) {
    const at = vocab[gram];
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

export function scoreTfidf(text, model) {
  const word = block(wordGrams(text, model.settings.word.ngrams), model.vocab.word,
    model.idf.word, model.weights, model.offsets.word);
  const char = block(charGrams(text, model.settings.char.ngrams), model.vocab.char,
    model.idf.char, model.weights, model.offsets.char);
  return 1 / (1 + Math.exp(-(word + char + model.bias)));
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
