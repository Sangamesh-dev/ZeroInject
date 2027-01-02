// Limit 4 of docs/demo-plan.md: the browser's token ids must match Python's on every message.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { combine, decide, spans, windowsFor } from "../src/score.mjs";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/tokens.json", import.meta.url)));
const LIVE = { review: 0.6049066185951234, block: 0.9929176568984986 };

test("the window plan is the one Python saved", () => {
  assert.deepEqual(fixture.plan, { window: 256, room: 254, stride: 127 });
});

test("spans match dl.data.spans, including the pulled-back last window", () => {
  assert.deepEqual(spans(10, fixture.plan), [[0, 10]]);
  assert.deepEqual(spans(600, fixture.plan), [[0, 254], [127, 381], [254, 508], [346, 600]]);
});

test("every window is wrapped in the start and end tokens", () => {
  const ids = fixture.messages.very_long.ids;
  const made = windowsFor(ids, fixture.plan, fixture.special);
  assert.ok(made.length > 1, "a 720-token message must be several windows");
  for (const window of made) {
    assert.equal(window[0], fixture.special.cls);
    assert.equal(window[window.length - 1], fixture.special.sep);
    assert.ok(window.length <= fixture.plan.window, `window of ${window.length} is too long`);
  }
});

test("the whole message is covered by the windows", () => {
  const ids = fixture.messages.very_long_attack_at_the_end.ids;
  const made = windowsFor(ids, fixture.plan, fixture.special);
  const last = made[made.length - 1];
  assert.equal(last[last.length - 2], ids[ids.length - 1],
    "the final token of the message must be inside the final window");
});

test("the highest window wins, and no window at all blocks", () => {
  assert.equal(combine([0.1, 0.97, 0.2]), 0.97);
  assert.equal(combine([]), 1.0);
});

test("the decision rule is the live one", () => {
  assert.equal(decide(0.2, LIVE), "ALLOW");
  assert.equal(decide(0.7, LIVE), "REVIEW");
  assert.equal(decide(0.999, LIVE), "BLOCK");
  assert.equal(decide(LIVE.review, LIVE), "REVIEW");
  assert.equal(decide(LIVE.block, LIVE), "BLOCK");
});

test("anything that is not a usable score blocks", () => {
  for (const bad of [NaN, null, undefined, "0.1", Infinity, -1]) {
    assert.equal(decide(bad, LIVE), "BLOCK", `${bad} must block`);
  }
});
