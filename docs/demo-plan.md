# Running the detector in a visitor's browser: feasibility limits

Written before anything was converted. This is a **feasibility test only**: no UI design, no
deployment, no upload. The question is narrow -- can `deberta-2-seed0`, the model the API actually
runs, score a message inside a visitor's browser and return the same decision Python returns?

The live thresholds do not move for this exercise: review `0.6049066185951234`, block
`0.9929176568984986`, read from `data/dl_results.json` for run `deberta-2-seed0`.

## The six pass limits

A conversion passes only if it meets all six. If one is missed, it is reported missed and the limit
is not adjusted.

| # | Limit | Passes when |
|---|-------|-------------|
| 1 | decisions agree with the live model | at most **0.5%** of validation plus cleaning-dev messages get a different decision (ALLOW / REVIEW / BLOCK), live thresholds unchanged |
| 2 | attacks sent alone, missed | at most **16 of 400** (today 14) |
| 3 | validation normal messages held | at most **0.5%** |
| 4 | tokens identical to Python | the token id sequence matches on **every** test message, including emoji, Chinese, Cyrillic, zero-width characters and very long text |
| 5 | download size | at most **200 MB** for everything a visitor must fetch to score one message |
| 6 | speed | a 500-character message scored in under **1 second at p95**, in desktop Chrome with no GPU |

Limit 1 is the one that matters most. The other five can all pass while the browser still disagrees
with the server about what to block, and a demo that disagrees with the product is worse than no
demo.

Limit 5 counts the whole download, not just the weights: the ONNX file plus any external data file,
the tokenizer, and the runtime's own `.wasm` binaries.

Limit 6 says "no GPU" because that is the case that must work. WebGPU is measured as well, where the
browser has it, but it is not what the limit is about.

## What today's model costs before anything is converted

`data/dl/models/deberta-seed0.safetensors` is **541 MiB** (567,595,436 bytes) of float32 weights,
plus a tokenizer folder. That is 2.7 times limit 5 before a single byte of runtime is counted, so
**float32 cannot pass**, and fp16 at about 271 MiB cannot either. Only 8-bit (about 136 MiB) and
4-bit (about 68 MiB) are even arithmetically capable of passing limit 5, and both change the weights,
which puts them straight at risk on limits 1, 2 and 3. That tension is the experiment.

## Pinned versions, and the documentation each decision rests on

Read before writing any conversion code, and pinned so the result is reproducible:

| Package | Version | Why this one |
|---|---|---|
| `onnxruntime-web` | **1.31.1** | latest published release (`npm view onnxruntime-web version`); the `1.32`/`1.33` entries on npm are dev builds |
| `onnxruntime-node` | **1.31.1** | same version as the web build, so a Node check and a browser check run the same kernels |
| `@huggingface/transformers` | **4.4.0** | latest published release of Transformers.js |

Facts taken from the official documentation, with the page each came from:

- **Choosing the execution provider.** ONNX Runtime Web's WebGPU page says to change the import
  `onnxruntime-web` to `onnxruntime-web/webgpu`, then "Specify 'webgpu' EP explicitly in session
  options:" with `executionProviders: ['webgpu']`.
  (https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html) The environment-flags page documents
  `'wasm'` as "The default CPU execution provider." and shows a fallback list
  `executionProviders: ['webgpu', 'wasm']`.
  (https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html)
- **Detecting WebGPU.** *Not documented.* None of the ONNX Runtime Web pages shows a feature check;
  the deployment page only notes "WebGPU is accessible only to secure contexts."
  (https://onnxruntime.ai/docs/tutorials/web/deploy.html) So the `navigator.gpu` check this project
  uses is **unverified against official documentation** and is written defensively: if anything about
  it throws, the path falls back to WASM.
- **Where the `.wasm` files must live.** "ONNX Runtime Web tries to locate the WebAssembly binary
  file(s) by using the relative path of the JavaScript code bundle", and otherwise
  `ort.env.wasm.wasmPaths` overrides it; "ONNX Runtime Web will fail to initialize" if they are not
  served correctly. With WebGPU the file used is `ort-wasm-simd-threaded.jsep.wasm`.
  (https://onnxruntime.ai/docs/tutorials/web/deploy.html)
- **Threads.** `env.wasm.numThreads` "default value is `0`, which means it will be determined by ONNX
  Runtime Web based on the environment", in browsers "half of `navigator.hardwareConcurrency` or
  `4`, whichever is smaller", and multi-threading needs `crossOriginIsolated` mode.
  (https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html) A plain static page
  is not cross-origin isolated, so the no-GPU measurement for limit 6 is single-threaded unless the
  host sends the isolation headers, which a feasibility test does not assume.
- **Quantization levels.** Transformers.js documents the dtypes as "full-precision (`"fp32"`),
  half-precision (`"fp16"`), 8-bit (`"q8"`, `"int8"`, `"uint8"`), and 4-bit (`"q4"`, `"bnb4"`,
  `"q4f16"`)", with `fp32` the WebGPU default and `q8` the WASM default.
  (https://huggingface.co/docs/transformers.js/en/guides/dtypes) The ONNX Runtime Web pages read say
  nothing about int4 or fp16 at all.
- **Exporting.** `optimum-cli export onnx --model local_path --task <task> <out_dir>/`, and "For
  local models, providing the `--task` argument is needed or it will default to the model
  architecture without any task specific head".
  (https://huggingface.co/docs/optimum/en/exporters/onnx/usage_guides/export_a_model)
- **Pipeline output.** The `text-classification` example returns
  `[{ label: 'POSITIVE', score: 0.999788761138916 }]`.
  (https://huggingface.co/docs/transformers.js/en/api/pipelines) Whether that score is a softmax or a
  sigmoid is **not stated** on the pages read, so this project does not use the pipeline's score: it
  reads the raw logits and applies the same sigmoid the Python detector applies, which is what
  limit 1 compares.

## How scoring must work in the browser

The same as `dl/deberta.py`, or limit 1 cannot pass:

- split the message into overlapping token windows of the size the saved settings give (window 256,
  overlapping by half), **not** one truncated window;
- score every window and take the **highest** score, not the first or the mean;
- compare that score against the live review and block thresholds.

## Failing safe

**Any error anywhere in the browser path must show BLOCK.** A model that will not download, a runtime
that will not initialize, a tokenizer mismatch, a scoring exception, a timeout -- all of them show
BLOCK, never ALLOW and never a blank result. A demo that silently allows a message because its model
failed to load teaches a visitor the opposite of what this project is for.

## The phone fallback

The TF-IDF model in `data/models/A.json` plus `A.npz` is 3.8 MB and needs no runtime at all. It is
measured as a separate candidate for phones, against **its own** accuracy on the same sets, never
DeBERTa's. Its numbers are reported under its own name; no figure from it is presented as what the
DeBERTa demo does.

## Hosting, not done here

GitHub rejects files over 100 MB, so a converted model either gets split across files or lives in a
Hugging Face model repository. Both options are compared on paper, and every training source's
licence is checked for whether the weights may be published at all. **Nothing is uploaded and no
weights are committed.**

## Not scored

No locked set and no final set is read or scored by anything in this exercise.
