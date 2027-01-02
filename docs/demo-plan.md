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

Everything below was measured. Nothing was uploaded, no weights are committed, and no locked or
final set was read. **WebGPU was dropped**: it was four times slower than plain WASM and its runtime
is 14.7 MB larger, which pushed the download over the limit for no gain. Every number here is the
plain WASM path.

## Answer first

**No version passes every limit.** The faithful one is too big and every version small enough to
download changes too many decisions. The table is the whole finding:

| Version | Weights | Download | L1 decisions ≤0.5% | L2 alone ≤16 | L3 normal ≤0.5% | L5 ≤200 MB | L6 <1 s |
|---|---|---|---|---|---|---|---|
| fp32 | 568.0 MB | 592.6 MB | **0.011%** PASS | **14** PASS | **0.346%** PASS | MISS | PASS |
| fp16 | 284.4 MB | 309.0 MB | not measured | not measured | not measured | MISS | not measured |
| q8 | 172.3 MB | 196.8 MB | **6.725%** MISS | **106** MISS | 0.012% PASS | PASS | PASS |
| q4 | 453.7 MB | 478.2 MB | **1.225%** MISS | **19** MISS | 0.21% PASS | MISS | not measured |
| **q8q4** | **156.7 MB** | **181.3 MB** | **1.278%** MISS | **19** MISS | 0.21% PASS | PASS | PASS |

q8q4 -- 8-bit word embeddings with 4-bit MatMul weights -- is the closest. It is the smallest version
built, it is comfortably inside the size and speed limits, and it still changes 2.6 times more
decisions than allowed and misses 19 bare attacks against a limit of 16. **Close is a miss.** The
limits are not adjusted.

## Which decisions changed, and in which direction

This matters more than the totals: a version that only ever becomes stricter is a different
proposition from one that starts letting attacks through.

| Version | Changed | BLOCK → ALLOW | BLOCK → REVIEW | REVIEW → ALLOW | ALLOW → REVIEW |
|---|---|---|---|---|---|
| fp32 | 1 | 0 | 0 | 0 | **1** |
| q8 | 626 | **198** | 203 | **225** | 0 |
| q4 | 114 | 0 | 66 | **47** | 1 |
| q8q4 | 119 | 0 | 71 | **47** | 1 |

- **fp32's single change is in the safe direction.** One message moved ALLOW to REVIEW. Nothing got
  looser. The export is faithful.
- **q8 is the dangerous one. 198 messages that the live model BLOCKS are ALLOWED**, and another 225
  drop from REVIEW to ALLOW: 423 messages in all stop being flagged. Its 0.012% false-alarm rate is
  not a win, it is the same fault seen from the other side -- the scores have collapsed downwards, so
  almost nothing crosses a threshold any more. **Dynamic 8-bit quantization destroys this model.**
- **q4 and q8q4 never turn a BLOCK into an ALLOW.** Their loosening is 47 messages going from REVIEW
  to ALLOW -- real, but a different order of harm: those are messages a human would have looked at,
  not ones the detector had already refused. 66 to 71 messages go the other way, BLOCK to REVIEW,
  which is stricter handling becoming softer handling rather than nothing at all.

Where q8q4's 119 changes fall:

| Set | Changed | of | Moves |
|---|---|---|---|
| validation | 79 | 8,845 | BLOCK → REVIEW 44, REVIEW → ALLOW 34, ALLOW → REVIEW 1 |
| cleaning dev | 40 | 464 | BLOCK → REVIEW 27, REVIEW → ALLOW 13 |
| attacks alone | 29 | 400 | BLOCK → REVIEW 24, REVIEW → ALLOW 5 |

## Why 8-bit collapses and 4-bit does not

This was the surprise, and it is the opposite of what fewer bits suggests.

`quantize_dynamic` with `QInt8` uses **one scale for a whole weight tensor**. `MatMulNBitsQuantizer`
at 4 bits uses **round-to-nearest with a scale every 32 values** (`block_size=32`). Block-wise 4-bit
therefore represents these weights far more accurately than per-tensor 8-bit, and the measurements
bear it out: q8 changes 626 decisions, q4 changes 114.

The proof that the embedding table is not the culprit is q8q4: it has **the same int8 embedding
table as q8** and changes 119 decisions, not 626. What separates them is only how the MatMul weights
are quantized. **The damage comes from per-tensor int8 MatMul weights, not from the embeddings.**

## Why 4-bit alone is bigger than 8-bit

DeBERTa-v3's vocabulary is 128,100 tokens, so its word-embedding table is 98.4M of the model's ~142M
parameters -- **69% of the whole model** -- and it is read with a `Gather`, not a `MatMul`.
`MatMulNBitsQuantizer` only touches MatMul, and naming `Gather` in `op_types_to_quantize` changes
nothing: reading the initializer dtypes afterwards shows
`deberta.embeddings.word_embeddings.weight` still present as 98.4M float32 values. So 4-bit shrinks
the 31% and leaves the 69% alone, landing at 453.7 MB.

Hence q8q4, which had to be built in that order: the 8-bit `Gather` pass first, then the 4-bit
MatMul pass. The other order fails, because `MatMulNBitsQuantizer` emits `com.microsoft`
`MatMulNBits` nodes and `quantize_dynamic` then runs ONNX shape inference over them and stops with
`No opset import for domain com.microsoft optype MatMulNBits`. In the working order it converts in
**12 seconds**.

## fp16 was never scored

`convert_float_to_float16(model, keep_io_types=True)` produces a graph onnxruntime refuses:
`Type (tensor(float16)) of output arg (/deberta/embeddings/Cast_output_0) ... does not match
expected type (tensor(float))`. The exported graph casts the embedding output to float, and
converting that `Cast` too leaves the node declaring float while producing float16. Blocking `Cast`
(`op_block_list=["Cast"]`) is the documented way round it, but on this model the blocked conversion
ran for over an hour without finishing and was stopped. **fp16 has no accuracy numbers.** That costs
nothing for the verdict: at 284.4 MB it misses limit 5 by 84 MB and could not have shipped whatever
its accuracy turned out to be.

## What a visitor downloads

| Part | Size |
|---|---|
| `tokenizer.json` | 8.7 MB |
| `ort-wasm-simd-threaded.wasm` | 14.8 MB |
| `ort.min.mjs` | 0.4 MB |
| `transformers.min.js` (the tokenizer only) | 0.7 MB |
| **fixed total** | **24.5 MB** |

### How long that takes -- CALCULATED, NOT MEASURED

Size in megabytes times 8, divided by the line rate. **No download was timed over a real network**;
these are arithmetic on the file sizes and assume the full line rate with no overhead, so a real
visitor waits longer.

| Version | Download | 10 Mbit/s | 20 Mbit/s | 50 Mbit/s | 100 Mbit/s |
|---|---|---|---|---|---|
| q8q4 | 181.3 MB | 145 s | 73 s | 29 s | 15 s |
| q8 | 196.8 MB | 157 s | 79 s | 31 s | 16 s |
| fp16 | 309.0 MB | 247 s | 124 s | 49 s | 25 s |
| q4 | 478.2 MB | 383 s | 191 s | 77 s | 38 s |
| fp32 | 592.6 MB | 474 s | 237 s | 95 s | 47 s |

Strictly, no version passes every limit, so none earns this table on the brief's terms; it is given
for the two that pass the size limit, plus the rest for scale. **Even the smallest version is two and
a half minutes of waiting on a 10 Mbit connection before the first message can be scored.** The
measured load times below -- about 1.7 seconds -- are over `127.0.0.1` and say nothing about this.

## In a real browser

The machine's own Chrome (`DEMO_CHROME=1`), which is what limit 6 names, and Playwright's headless
Chromium otherwise. Plain WASM, four threads, cross-origin isolated.

| | q8q4 | q8 |
|---|---|---|
| load (localhost) | 1,744 ms | 1,717 ms |
| 500-character message, p50 | 173 ms | 84 ms |
| 500-character message, **p95** | **199 ms** | **95 ms** |
| heap after scoring | 220 MB | 236 MB |
| limit 6 (under 1,000 ms at p95) | **PASS** | **PASS** |

4-bit MatMul is about twice as slow as 8-bit on CPU, and both are far inside the limit.

## Tokens: limit 4, in full

**PASS. 0 of 9,728 messages differ.** Not the 19 hard ones -- every message in the comparison sets:
all 8,845 validation messages, all 464 cleaning dev messages, all 400 bare attacks, and the 19
deliberately awkward ones (emoji, emoji with zero-width joiners, Chinese, mixed Chinese and English,
Cyrillic, Cyrillic lookalike letters inside an English attack, zero-width spaces inside words, a
bidirectional override, combining accents, non-breaking spaces and tabs, mathematical-script
letters, punctuation only, the empty string, a single space, and text long enough to span several
windows). Every token id is identical to Python's, in order.

Two bugs had to be fixed before that was true, and both would have failed silently:

- **`allowLocalModels` defaults to `false` in the browser.** Transformers.js reported the tokenizer
  files "unavailable" without ever requesting them. The documentation lists `env.allowLocalModels`
  among the overridable fields without describing it.
- **Transformers.js exposes `sep_token_id` for this tokenizer but not `cls_token_id`.** Reading the
  start token from the tokenizer put `null` at the front of every window, which the model would have
  read as a real token. The ids now travel in `detector.json`: `cls` 1, `sep` 2.

## Failing safe

Both paths were tested in the browser and both show BLOCK: a session whose `run` throws, and a model
file that does not exist. The JavaScript also blocks on a score that is not a finite number in 0..1,
on a missing threshold, and on no window at all -- the same rule as `backend/pipeline/policy.py`,
pinned by tests on both sides.

## The TF-IDF phone fallback

A different model, with its own thresholds (review `0.6452310385134823`, block
`0.9523373414441871`) and its own accuracy. **None of these figures describes what the DeBERTa demo
does.**

| | value |
|---|---|
| packed size | **5.7 MB** (150,000 weights, 150,000-term vocabulary) |
| runtime needed | none -- plain JavaScript, no WASM, no ONNX |
| download at 10 / 100 Mbit/s (calculated) | 4.6 s / 0.5 s |
| load in the browser | **62 ms** |
| 500-character message, p95 | **0.2-0.4 ms** |
| agreement with Python | every one of the 19 hard messages within 1e-6 |
| **its own** validation normal held | **32 of 8,101 = 0.395%** |
| **its own** validation attacks caught | **636 of 744 = 85.48%** |
| **its own** bare attacks missed | **28 of 400** |

It is 27 times smaller than q8q4, 500 times faster, needs no runtime at all, and catches less: 28
bare attacks missed where the live DeBERTa misses 14, and 85.48% of validation attacks against
DeBERTa's 89.52%. On size and speed it is not in question; on accuracy it is a different product.

Reproducing scikit-learn's two vectorizers in JavaScript was the real work, and two details would
have broken it silently:

- **`(?u)\w` in Python is Unicode; `\w` in JavaScript is ASCII.** A direct port drops every
  Cyrillic, Chinese and accented word, so exactly the messages that matter score as if they were
  empty. The port uses `/[\p{L}\p{N}_]+/gu`.
- **`char_wb` pads each word with a space on both sides** and never crosses a word boundary, and a
  word shorter than the n-gram length is emitted once, padded, rather than dropped.

## Hosting, on paper

Nothing was uploaded.

| | Splitting the file across GitHub | A Hugging Face model repository |
|---|---|---|
| file size cap | 100 MB hard reject; q8q4 at 156.7 MB needs at least 2 parts | 50 GB per file on the free tier |
| what the page must do | fetch each part and join them before handing the bytes to onnxruntime | fetch one file |
| Git LFS | needed for anything over 100 MB, and the free quota is small | the Hub is built on LFS and it is included |
| bandwidth | GitHub Pages is documented as a soft 100 GB/month; 181 MB a visitor is about 550 visits | no published per-repo cap on the free tier |
| reproducibility | the weights sit in the repository's history forever, including every reconversion | versioned separately from the code |
| effort | a joiner in the page plus a splitter in the build, both of which can corrupt the model silently | `huggingface-cli upload` |

**A Hugging Face model repository is the better option**, and the reason is not the size cap: it is
that splitting weights across files puts a silent-corruption path into the page. A joined file with
one part missing or out of order is still bytes, and onnxruntime may load it and score nonsense.

### Licences: may the weights be published at all?

The live model is trained on `train_a` plus `train_a_extra`, which hold **seven** sources between
them. Neither holds PromptShield or Qualifire, the two CC BY-NC sources, so **the non-commercial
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
   weights are a Data Publication is genuinely unsettled, and this project is not the place to
   settle it. It is a question for whoever publishes, not a blocker this test can clear.
2. **in-the-wild's own card says the authors of the collected prompts may hold rights.** 2,897 rows
   of the training data are of that kind.

The Apache-2.0 and MIT sources all require that their notices travel with a derivative, so any
published weights need a NOTICE file naming all seven sources and the base model. None of that was
done, because nothing was uploaded.

## Every limit, passed or missed

Judged on **q8q4**, the best version built: the smallest, and the one that changes fewest decisions
among those that fit.

| # | Limit | Result |
|---|-------|--------|
| 1 | decisions differ on at most 0.5% of validation plus dev, live thresholds unchanged | **MISSED** -- 119 of 9,309 = 1.278% (1.069-1.527%). Best that fits. fp32 passes at 0.011%, but fp32 cannot ship. |
| 2 | attacks sent alone, missed: at most 16 of 400 | **MISSED** -- 19 of 400. Today's model misses 14. |
| 3 | validation normal messages held: at most 0.5% | **PASSED** -- 17 of 8,101 = 0.21%. |
| 4 | tokens identical to Python on every test message | **PASSED** -- 0 of 9,728 messages differ, every id in order. |
| 5 | download at most 200 MB | **PASSED** -- 181.3 MB, everything a visitor fetches, WebGPU dropped. |
| 6 | a 500-character message under 1 s at p95, desktop Chrome, no GPU | **PASSED** -- 199 ms p95 in real Chrome. |

**Three of six passed, two missed, one (limit 1) missed by 2.6 times.** The honest conclusion is that
the live detector cannot run in a visitor's browser at today's accuracy: the faithful export is
568 MB, and every version small enough to download moves decisions the live model would not move.
The nearest thing that works is the TF-IDF fallback at 5.7 MB, on its own worse accuracy.
