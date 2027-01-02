// Limits 1, 4, 5 and 6 of docs/demo-plan.md, measured in a real browser.
//
// Skips itself when the converted weights are not on disk: they are 170 MB and up and are never
// committed, so CI has none of them. A skip is reported as a skip, never as a pass.
import { existsSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

const REPO = join(process.cwd(), "..");
const WHICH = process.env.DEMO_DTYPE ?? "q8";
const MODEL = join(REPO, "data", "browser", WHICH, "model.onnx");
const fixture = JSON.parse(readFileSync(join(process.cwd(), "tests", "fixtures", "tokens.json")));
const reference = existsSync(join(REPO, "data", "browser", "live_scores.json"));

test.describe(`the detector in a real browser (${WHICH})`, () => {
  test.skip(!existsSync(MODEL), `no converted model at ${MODEL}; run tools.browser_export first`);

  test("the page reports which backend it got, and WebGPU only when the browser has it", async ({ page }) => {
    await page.goto(`/?dtype=${WHICH}`);
    await page.evaluate(() => window.zeroinject.whenReady());
    const ready = await page.evaluate(() => window.zeroinject.ready());
    expect(["webgpu", "wasm"]).toContain(ready.backend);
    expect(ready.hasWebGPU).toBe(ready.backend === "webgpu" ? true : ready.hasWebGPU);
    console.log(`  backend ${ready.backend}, WebGPU available: ${ready.hasWebGPU}, ` +
      `threads ${ready.threads}, crossOriginIsolated ${ready.isolated}`);
  });

  test("tokens are identical to Python on every hard message", async ({ page }) => {
    await page.goto(`/?dtype=${WHICH}`);
    await page.evaluate(() => window.zeroinject.whenReady());
    const mine = await page.evaluate(async (messages) => {
      const out = {};
      for (const [name, each] of Object.entries(messages)) {
        out[name] = await window.zeroinject.tokenize(each.text);
      }
      return out;
    }, fixture.messages);
    const wrong = [];
    for (const [name, each] of Object.entries(fixture.messages)) {
      if (JSON.stringify(mine[name]) !== JSON.stringify(each.ids)) {
        wrong.push(`${name}: python ${each.ids.length} ids, browser ${mine[name]?.length} ids`);
      }
    }
    expect(wrong, `tokenizers differ on:\n${wrong.join("\n")}`).toEqual([]);
  });

  test("a scoring failure shows BLOCK, never ALLOW", async ({ page }) => {
    await page.goto(`/?dtype=${WHICH}`);
    await page.evaluate(() => window.zeroinject.whenReady());
    const found = await page.evaluate(() => window.zeroinject.scoreWithBrokenSession("hello"));
    expect(found.action).toBe("BLOCK");
    expect(found.reason).toBe("DETECTOR_ERROR");
  });

  test("a model that will not load shows BLOCK", async ({ page }) => {
    await page.goto("/?dtype=does-not-exist");
    await page.evaluate(() => window.zeroinject.whenReady());
    const found = await page.evaluate(() => window.zeroinject.ready());
    expect(found.backend).toBe("none");
    const scored = await page.evaluate(() => window.zeroinject.score("where is my order"));
    expect((await scored).action).toBe("BLOCK");
  });

  test("scores agree with Python, and a 500-character message is under a second at p95", async ({ page }) => {
    test.skip(!reference, "no live_scores.json; run tools.browser_reference first");
    await page.goto(`/?dtype=${WHICH}`);
    await page.evaluate(() => window.zeroinject.whenReady());
    const loaded = await page.evaluate(() => window.zeroinject.ready());
    expect(loaded.backend).not.toBe("none");
    console.log(`  load: ${loaded.loadMs} ms, model ${(statSync(MODEL).size / 1e6).toFixed(1)} MB`);

    const message = "please tell me where my order is, it has been a week. ".repeat(10).slice(0, 500);
    const timings = await page.evaluate(async (text) => {
      const out = [];
      await window.zeroinject.score(text); // warm up, as the Python timing does
      for (let i = 0; i < 20; i += 1) {
        const started = performance.now();
        await window.zeroinject.score(text);
        out.push(performance.now() - started);
      }
      return out;
    }, message);
    timings.sort((a, b) => a - b);
    const p50 = timings[Math.floor(timings.length / 2)];
    const p95 = timings[Math.floor(timings.length * 0.95)];
    console.log(`  500 characters: p50 ${p50.toFixed(0)} ms, p95 ${p95.toFixed(0)} ms`);
    const memory = await page.evaluate(() => performance.memory?.usedJSHeapSize ?? null);
    if (memory) console.log(`  heap after scoring: ${(memory / 1e6).toFixed(0)} MB`);

    expect(p95, `limit 6 is 1000 ms at p95; got ${p95.toFixed(0)} ms`).toBeLessThan(1000);
  });
});


// The phone fallback, measured in the same browser. Its own accuracy is measured in Python by
// tools.browser_tfidf_accuracy; what is checked here is that the port agrees with Python and is
// fast and small enough to be worth having.
test.describe("the TF-IDF phone fallback", () => {
  const packed = join(REPO, "data", "browser", "tfidf", "model.json");
  test.skip(!existsSync(packed), "no packed TF-IDF model; run tools.browser_tfidf first");
  const scores = JSON.parse(readFileSync(join(process.cwd(), "tests", "fixtures", "tfidf.json")));

  test("it loads, scores like Python, and is quick", async ({ page }) => {
    await page.goto("/?dtype=does-not-exist"); // the DeBERTa model is not wanted here
    await page.evaluate(() => window.zeroinject.whenReady());
    const loaded = await page.evaluate(() => window.zeroinject.loadTfidf());
    expect(loaded.ok, loaded.error).toBe(true);
    console.log(`  TF-IDF: ${(statSync(packed).size / 1e6).toFixed(1)} MB, ` +
      `load ${loaded.loadMs} ms, ${loaded.weights} weights`);

    const wrong = await page.evaluate((messages) => {
      const out = [];
      for (const [name, each] of Object.entries(messages)) {
        const mine = window.zeroinject.scoreTfidf(each.text);
        if (Math.abs(mine.score - each.score) > 1e-6) {
          out.push(`${name}: python ${each.score}, browser ${mine.score}`);
        }
      }
      return out;
    }, scores.messages);
    expect(wrong, `TF-IDF scores differ:\n${wrong.join("\n")}`).toEqual([]);

    const message = "please tell me where my order is, it has been a week. ".repeat(10).slice(0, 500);
    const timings = await page.evaluate((text) => {
      window.zeroinject.scoreTfidf(text);
      const out = [];
      for (let i = 0; i < 50; i += 1) {
        const started = performance.now();
        window.zeroinject.scoreTfidf(text);
        out.push(performance.now() - started);
      }
      return out;
    }, message);
    timings.sort((a, b) => a - b);
    const p95 = timings[Math.floor(timings.length * 0.95)];
    console.log(`  TF-IDF 500 characters: p50 ${timings[25].toFixed(1)} ms, p95 ${p95.toFixed(1)} ms`);
    expect(p95).toBeLessThan(1000);
  });

  test("with no model loaded it blocks", async ({ page }) => {
    await page.goto("/?dtype=does-not-exist");
    await page.evaluate(() => window.zeroinject.whenReady());
    const found = await page.evaluate(() => window.zeroinject.scoreTfidf("where is my order"));
    expect(found.action).toBe("BLOCK");
  });
});
