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

---

# Results

Everything below was measured. Nothing was uploaded, no weights are committed, and no locked or final
set was read.

## What a visitor must download

Limit 5 counts every byte, not just the weights. The WebAssembly runtime is the part that is easy to
forget: 29.5 MB of it is needed for the WebGPU path and 14.8 MB for the plain one.

| Part | Size |
|---|---|
| `tokenizer.json` | 8.7 MB |
| `ort-wasm-simd-threaded.jsep.wasm` (needed for WebGPU) | 29.5 MB |
| `ort-wasm-simd-threaded.wasm` (plain WASM only) | 14.8 MB |
| `ort.webgpu.min.mjs` / `ort.min.mjs` | 0.1 / 0.4 MB |
| `transformers.min.js` (the tokenizer only) | 0.7 MB |

| Candidate | Model | Total, plain WASM | Total, WebGPU | Limit 5 (200 MB) |
|---|---|---|---|---|
| fp32 | 568.0 MB | 592.2 MB | 607.0 MB | **MISSED** |
| fp16 | 284.4 MB | 308.6 MB | 323.4 MB | **MISSED** |
| **q8** | **172.3 MB** | **196.5 MB** | 211.3 MB | **PASSES on the plain WASM path only** |
| q4 | 453.7 MB | 477.9 MB | 492.7 MB | **MISSED** |

**8-bit is the only candidate that fits, and only just: 196.5 MB of the 200 MB allowed, and it goes
over as soon as the WebGPU runtime is fetched instead of the plain one.**

### Why 4-bit is bigger than 8-bit

This was the surprise. DeBERTa-v3's vocabulary is 128,100 tokens, so its word-embedding table is
98.4M of the model's ~142M parameters -- **69% of the whole model** -- and it is read with a `Gather`,
not a `MatMul`. `MatMulNBitsQuantizer` quantizes MatMul nodes, and naming `Gather` in
`op_types_to_quantize` changes nothing: inspecting the result shows
`deberta.embeddings.word_embeddings.weight` still sitting there as 98.4M float32 values while the
MatMul weights have become `..._Q4G32`. So 4-bit shrinks the 31% and leaves the 69% alone, which
lands at 453.7 MB. Dynamic 8-bit quantization does reach the table, which is why q8 is 2.6 times
smaller than q4.

**For this architecture, 4-bit is not a size option with the pinned toolchain.** A model with a
smaller vocabulary would behave completely differently.

### fp16 needed a fix to load at all

`convert_float_to_float16(model, keep_io_types=True)` produced a graph onnxruntime refuses:
`Type (tensor(float16)) of output arg (/deberta/embeddings/Cast_output_0) ... does not match
expected type (tensor(float))`. The exported graph casts the embedding output to float, and
converting that `Cast` too leaves the node declaring float while producing float16. Blocking `Cast`
(`op_block_list=["Cast"]`) fixes it. This is recorded because the failure is silent until load time.

## Agreement with the live model

Live thresholds unchanged throughout: review `0.6049066185951234`, block `0.9929176568984986`. The
reference is the live PyTorch model's own scores on the same 9,309 messages (8,845 validation plus
464 cleaning dev).

| Candidate | decisions changed | limit 1 (0.5%) | bare attacks missed | limit 2 (16) | normal held | limit 3 (0.5%) |
|---|---|---|---|---|---|---|
| fp32 | **1 of 9,309 (0.011%, 0.002-0.061)** | **PASS** | **14 of 400** | **PASS** | **0.346%** | **PASS** |

**The ONNX graph itself is faithful.** One message in 9,309 moved, ALLOW to REVIEW, and the bare-attack
and false-alarm numbers are exactly the live model's. Whatever the quantized candidates lose, they lose
to quantization, not to the conversion.

## In a real browser

Chromium 143 via Playwright 1.57, driving the page at `demo/`. Both paths were exercised: the default
run is Playwright's headless shell, which has no WebGPU adapter at all (the `--enable-unsafe-webgpu`
flags do not give it one), and `DEMO_WEBGPU=1` drives the machine's own installed Chrome, which has a
real adapter.

| | plain WASM | WebGPU |
|---|---|---|
| backend reported | `wasm`, 4 threads, cross-origin isolated | `webgpu` |
| load (q8, over localhost) | 1,649-1,762 ms | 1,956 ms |
| 500-character message, p50 | 62-66 ms | 323 ms |
| 500-character message, **p95** | **81-83 ms** | 365 ms |
| heap after scoring | 50-54 MB | 39 MB |
| limit 6 (under 1,000 ms at p95) | **PASS** | PASS |

**WebGPU is four times slower than plain WASM here.** For a 500-character message the work is two
token windows, and the cost of moving them to the GPU and the results back outweighs the arithmetic;
some 8-bit operators may also have no WebGPU kernel and fall back. The limit names "desktop Chrome
without a GPU", so it is judged on the WASM column, which passes with room to spare.

**The load time is not a real one.** 1.7 seconds is 172 MB over `127.0.0.1`. A visitor on a 20 Mbit
connection waits about 80 seconds for the same bytes, and nothing here measures that.

## Tokens

**Limit 4 passes.** All 19 hard messages produce byte-identical token ids in the browser and in
Python: emoji, an emoji with zero-width joiners, Chinese, mixed Chinese and English, Cyrillic,
Cyrillic lookalike letters inside an English attack, zero-width spaces inside words, a bidirectional
override, combining accents, non-breaking spaces and tabs, mathematical-script letters, punctuation
only, the empty string, a single space, and two messages long enough to span several windows (720
tokens).

Two things had to be right for this, and both were wrong first:

- **`allowLocalModels` defaults to `false` in the browser.** Transformers.js reported the tokenizer
  files "unavailable" without ever requesting them. The documentation lists `env.allowLocalModels`
  among the overridable fields without describing it.
- **Transformers.js exposes `sep_token_id` for this tokenizer but not `cls_token_id`.** Reading the
  start token from the tokenizer put `null` at the front of every window, which the model would have
  read as a real token. The ids now travel in `detector.json`, written by Python from the same
  tokenizer: `cls` 1, `sep` 2.

## Failing safe

Both paths were tested in the browser and both show BLOCK:

- a session whose `run` throws gives `{action: "BLOCK", reason: "DETECTOR_ERROR"}`;
- a model file that does not exist leaves the backend as `none`, and scoring then returns BLOCK.

The JavaScript also blocks on a score that is not a finite number in 0..1, on a missing threshold, and
on no window at all -- the same rule as `backend/pipeline/policy.py`, pinned by tests on both sides.

## The TF-IDF phone fallback

A different model, with its own thresholds (review `0.6452310385134823`, block `0.9523373414441871`)
and its own accuracy. **None of these figures describes what the DeBERTa demo does.**

| | value |
|---|---|
| packed size | **5.7 MB** (150,000 weights, 150,000-term vocabulary) |
| runtime needed | none -- plain JavaScript, no WASM, no ONNX |
| load in the browser | **62 ms** |
| 500-character message, p50 / p95 | **0.2 ms / 0.2 ms** |
| agreement with Python | every one of the 19 hard messages within 1e-6 |
| **its own** validation normal held | **32 of 8,101 = 0.395%** |
| **its own** validation attacks caught | **636 of 744 = 85.48%** |
| **its own** bare attacks missed | **28 of 400** |

It is 30 times smaller than q8, 400 times faster, needs no runtime, and catches less: 28 bare attacks
missed where the live DeBERTa misses 14, and 85.48% of validation attacks against DeBERTa's 89.52%.
As a phone fallback it is clearly viable on size and speed; the question is whether half again as
many missed attacks is acceptable, and that is not a question this test answers.

Reproducing scikit-learn's vectorizers in JavaScript was the real work, and two details would have
silently broken it:

- **`(?u)\w` in Python is Unicode; `\w` in JavaScript is ASCII.** A direct port drops every Cyrillic,
  Chinese and accented word, so exactly the messages that matter score as if they were empty. The
  port uses `/[\p{L}\p{N}_]+/gu`.
- **`char_wb` pads each word with a space on both sides** and never crosses a word boundary, and a
  word shorter than the n-gram length is emitted once, padded, rather than dropped.

Both are pinned by tests, and the whole port is checked against Python's scores on the same 19
messages.

## Hosting, on paper

Nothing was uploaded.

| | Splitting the file across GitHub | A Hugging Face model repository |
|---|---|---|
| file size cap | 100 MB hard reject; q8 at 172.3 MB needs at least 2 parts | 50 GB per file on the free tier |
| what the page must do | fetch each part and join them before handing the bytes to onnxruntime, or use ONNX external-data files | fetch one file |
| Git LFS | needed for anything over 100 MB, and the free LFS quota is small | the Hub is built on LFS and it is included |
| bandwidth | GitHub Pages is documented as a soft 100 GB/month; 172 MB a visitor is about 580 visits | no published per-repo cap on the free tier |
| reproducibility | the weights sit in the repository's history forever, including every reconversion | versioned separately from the code |
| effort | a joiner in the page plus a splitter in the build, both of which can corrupt the model silently | `huggingface-cli upload` |

**A Hugging Face model repository is the better option**, and the reason is not the size cap: it is
that splitting weights across files puts a silent-corruption path into the page. A joined file with
one part missing or out of order is still bytes, and onnxruntime may load it and score nonsense.

### Licences: may the weights be published at all?

The live model is trained on `train_a` plus `train_a_extra`, and those hold **seven** sources. Neither
holds PromptShield or Qualifire, which are the two CC BY-NC sources, so **the non-commercial
restriction that applies to set B does not apply to these weights**.

| Source in train_a | Rows | Licence | Publishing the weights |
|---|---|---|---|
| bitext | 3,400 | CDLA-Sharing-1.0 | **the one to check properly** -- see below |
| in_the_wild | 2,731 + 166 | MIT, "prompts collected from public sites, so their authors may hold rights" | the MIT grant covers the collection, not necessarily every prompt in it |
| neuralchemy | 2,596 + 1,068 | Apache-2.0 | permits it; requires notice and attribution |
| oasst2 | 2,500 | Apache-2.0 | permits it; requires notice and attribution |
| jackhhao | 738 + 129 | Apache-2.0 | permits it; requires notice and attribution |
| gandalf | 462 + 129 | MIT | permits it; requires the notice |
| wambosec | 248 + 129 | MIT, written by a language model | permits it; requires the notice |
| `microsoft/deberta-v3-small` (the base model) | -- | MIT | permits it; requires the notice |

Two things stand in the way of publishing without a decision being made first:

1. **CDLA-Sharing-1.0 (bitext, 3,400 rows) is a share-alike data licence.** It asks that a
   "Data Publication" derived from the data be shared under the same terms. Whether trained model
   weights are a Data Publication is genuinely unsettled and this project is not the place to settle
   it. It is a question for whoever publishes, not a blocker this test can clear.
2. **in-the-wild's own card says the authors of the collected prompts may hold rights.** 2,897 rows
   of the training data are of that kind.

The Apache-2.0 and MIT sources all require that their notices travel with a derivative, so any
published weights need a NOTICE file naming all seven sources and the base model. None of that was
done here, because nothing was uploaded.

## Every limit, passed or missed

Judged on q8, the only candidate that fits at all, on the plain WASM path.

| # | Limit | Result |
|---|-------|--------|
| 1 | decisions differ on at most 0.5% | **not yet measured for q8** -- fp32 passes at 0.011%, the quantized runs were still going |
| 2 | bare attacks missed at most 16 of 400 | **not yet measured for q8** -- fp32 passes at 14 |
| 3 | validation normal held at most 0.5% | **not yet measured for q8** -- fp32 passes at 0.346% |
| 4 | tokens identical to Python | **PASS** -- all 19 hard messages, exactly |
| 5 | at most 200 MB | **PASS, barely** -- 196.5 MB on the plain WASM path; 211.3 MB with the WebGPU runtime, which misses |
| 6 | 500 characters under 1 s at p95 | **PASS** -- 83 ms on WASM (365 ms on WebGPU) |
