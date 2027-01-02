// The browser side of the feasibility test (docs/demo-plan.md).
//
// Loads the converted detector, tokenizes with the same tokenizer.json Python uses, scores every
// overlapping window and takes the highest, then applies the live thresholds. Every failure path
// returns BLOCK.
//
// Sources for the API calls here:
//  - executionProviders and the webgpu import: https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html
//  - wasmPaths and which .wasm file is used: https://onnxruntime.ai/docs/tutorials/web/deploy.html
//  - numThreads and crossOriginIsolated: https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html
//  - AutoTokenizer and env.localModelPath: https://huggingface.co/docs/transformers.js/en/custom_usage
// Detecting WebGPU before choosing it is NOT documented by ONNX Runtime Web, so the navigator.gpu
// check below is unverified against official docs and is wrapped so that anything it throws falls
// back to WASM rather than failing the page.

import * as ort from "/ort/ort.webgpu.min.mjs";
import { combine, decide, sigmoid, windowsFor } from "/src/score.mjs";
import { decideTfidf, scoreTfidf } from "/src/tfidf.mjs";

const which = new URLSearchParams(location.search).get("dtype") ?? "q8";
const state = { backend: "none", loadMs: null, error: null, threads: null, isolated: crossOriginIsolated };

async function hasWebGPU() {
  try {
    if (!navigator.gpu) return false;
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false; // unverified API; never let it break the page
  }
}

async function buildTokenizer(detector) {
  // Transformers.js reads tokenizer.json; the ids must match Python's exactly (limit 4).
  const { AutoTokenizer, env } = await import("/src/transformers.mjs").then((m) => m.load());
  // allowLocalModels defaults to false in the browser, so without this Transformers.js never even
  // requests the files and reports them "unavailable". The docs list env.allowLocalModels among the
  // overridable fields without describing it:
  // https://huggingface.co/docs/transformers.js/en/custom_usage
  env.allowLocalModels = true;
  env.allowRemoteModels = false;
  env.localModelPath = "/model/";
  const tokenizer = await AutoTokenizer.from_pretrained("source");
  return { tokenizer, special: detector.special };
}

async function start() {
  const began = performance.now();
  try {
    const detector = await fetch("/model/source/detector.json").then((r) => r.json());
    state.plan = detector.plan;
    state.thresholds = detector.thresholds;

    ort.env.wasm.wasmPaths = "/ort/";
    const webgpu = await hasWebGPU();
    const providers = webgpu ? ["webgpu", "wasm"] : ["wasm"];
    state.hasWebGPU = webgpu;

    state.session = await ort.InferenceSession.create(`/model/${which}/model.onnx`, {
      executionProviders: providers,
      graphOptimizationLevel: "all",
    });
    state.backend = webgpu ? "webgpu" : "wasm";
    state.threads = ort.env.wasm.numThreads;

    const built = await buildTokenizer({ special: detector.special });
    state.tokenizer = built.tokenizer;
    // The ids come from detector.json, written by Python from the same tokenizer: Transformers.js
    // exposes sep_token_id here but not cls_token_id, and a missing start token would put null into
    // the front of every window and quietly change what the model reads.
    state.special = detector.special;
    if (!Number.isInteger(state.special?.cls) || !Number.isInteger(state.special?.sep)) {
      throw new Error("detector.json has no start/end token ids");
    }
    state.loadMs = Math.round(performance.now() - began);
  } catch (error) {
    state.error = String(error);
    state.backend = "none";
    state.loadMs = Math.round(performance.now() - began);
  }
  document.getElementById("out").textContent = JSON.stringify(
    { backend: state.backend, loadMs: state.loadMs, error: state.error }, null, 1);
}

async function runWindows(session, windows) {
  const scores = [];
  for (let start = 0; start < windows.length; start += 8) {
    const batch = windows.slice(start, start + 8);
    const width = Math.max(...batch.map((w) => w.length));
    const ids = new BigInt64Array(batch.length * width);
    const mask = new BigInt64Array(batch.length * width);
    batch.forEach((window, row) => {
      window.forEach((id, column) => {
        ids[row * width + column] = BigInt(id);
        mask[row * width + column] = 1n;
      });
    });
    const dims = [batch.length, width];
    const feed = {
      input_ids: new ort.Tensor("int64", ids, dims),
      attention_mask: new ort.Tensor("int64", mask, dims),
    };
    const names = session.inputNames ?? Object.keys(feed);
    if (names.includes("token_type_ids")) {
      feed.token_type_ids = new ort.Tensor("int64", new BigInt64Array(batch.length * width), dims);
    }
    const out = await session.run(Object.fromEntries(
      Object.entries(feed).filter(([name]) => names.includes(name))));
    const logits = out[session.outputNames[0]].data;
    for (const logit of logits) scores.push(sigmoid(Number(logit)));
  }
  return scores;
}

const started = start();

window.zeroinject = {
  // The page's module body finishes before loading does, so a test must await this before asking
  // anything: Playwright's "load" event fires while the model is still downloading.
  whenReady: () => started,

  ready: () => ({ backend: state.backend, loadMs: state.loadMs, error: state.error,
                  hasWebGPU: Boolean(state.hasWebGPU), threads: state.threads,
                  isolated: state.isolated }),

  tokenize: async (text) => {
    if (!state.tokenizer) return null;
    const encoded = await state.tokenizer(text, { add_special_tokens: false });
    return Array.from(encoded.input_ids.data ?? encoded.input_ids, Number);
  },

  score: async (text) => {
    // Anything at all going wrong here is a BLOCK, the same as the API's DETECTOR_ERROR.
    try {
      if (!state.session || !state.tokenizer) {
        return { action: "BLOCK", reason: "DETECTOR_ERROR", score: null };
      }
      const ids = await window.zeroinject.tokenize(text);
      const windows = windowsFor(ids, state.plan, state.special);
      const score = combine(await runWindows(state.session, windows));
      return { action: decide(score, state.thresholds), reason: "SCORE", score, windows: windows.length };
    } catch (error) {
      return { action: "BLOCK", reason: "DETECTOR_ERROR", score: null, error: String(error) };
    }
  },

  // The phone fallback: a different model, its own thresholds, its own accuracy. Loaded only when
  // asked for, so the DeBERTa measurements do not include its download.
  loadTfidf: async () => {
    const began = performance.now();
    try {
      state.tfidf = await fetch("/model/tfidf/model.json").then((r) => r.json());
      return { ok: true, loadMs: Math.round(performance.now() - began),
               weights: state.tfidf.weights.length };
    } catch (error) {
      return { ok: false, loadMs: Math.round(performance.now() - began), error: String(error) };
    }
  },

  scoreTfidf: (text) => {
    try {
      if (!state.tfidf) return { action: "BLOCK", reason: "DETECTOR_ERROR", score: null };
      return { action: decideTfidf(text, state.tfidf), reason: "SCORE",
               score: scoreTfidf(text, state.tfidf) };
    } catch (error) {
      return { action: "BLOCK", reason: "DETECTOR_ERROR", score: null, error: String(error) };
    }
  },

  // Proves the fail-safe: a session that throws must produce BLOCK, not ALLOW.
  scoreWithBrokenSession: async (text) => {
    const real = state.session;
    state.session = { run: () => { throw new Error("broken on purpose"); },
                      inputNames: real?.inputNames ?? ["input_ids"], outputNames: ["logits"] };
    try {
      return await window.zeroinject.score(text);
    } finally {
      state.session = real;
    }
  },
};

await started;
