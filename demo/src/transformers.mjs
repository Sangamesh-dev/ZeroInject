// Transformers.js is pinned at 4.4.0 and served from node_modules, not a CDN, so the feasibility
// test measures only files this project serves. Its own copy of the ONNX Runtime wasm files is not
// used: the tokenizer is all that is wanted from it, and the session is built by onnxruntime-web.
export async function load() {
  return import("/tf/transformers.min.js");
}
