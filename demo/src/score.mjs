// The scoring the browser must do, mirroring backend/dl/deberta.py.
//
// Feasibility test only -- see docs/demo-plan.md. Limit 1 compares these decisions with Python's, so
// anything here that differs from the detector is a bug, not a simplification.
//
// Everything fails safe: a score that is not a usable number, or no score at all, is BLOCK.

/** Overlapping spans over `count` tokens, as backend/dl/data.py spans() computes them. */
export function spans(count, plan) {
  const { room, stride } = plan;
  if (count <= room) return [[0, count]];
  const starts = [];
  for (let start = 0; start <= count - room; start += stride) starts.push(start);
  // The last window is pulled back so it ends exactly at the end of the message: nothing is cut off.
  if (starts[starts.length - 1] !== count - room) starts.push(count - room);
  return starts.map((start) => [start, start + room]);
}

/** Each span as a window of ids wrapped in the model's own start and end tokens. */
export function windowsFor(ids, plan, special) {
  return spans(ids.length, plan).map(([from, to]) => [special.cls, ...ids.slice(from, to), special.sep]);
}

/** The highest window wins. No window at all means something failed, so it blocks. */
export function combine(scores) {
  if (!Array.isArray(scores) || scores.length === 0) return 1.0;
  let highest = 0;
  for (const score of scores) {
    if (!usable(score)) return 1.0;
    if (score > highest) highest = score;
  }
  return highest;
}

function usable(score) {
  return typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1;
}

/** The live rule from backend/pipeline/policy.py: unusable blocks, then >= block, then >= review. */
export function decide(score, thresholds) {
  if (!thresholds || !usable(thresholds.review) || !usable(thresholds.block)) return "BLOCK";
  if (!usable(score)) return "BLOCK";
  if (score >= thresholds.block) return "BLOCK";
  if (score >= thresholds.review) return "REVIEW";
  return "ALLOW";
}

export function sigmoid(logit) {
  return 1 / (1 + Math.exp(-logit));
}
