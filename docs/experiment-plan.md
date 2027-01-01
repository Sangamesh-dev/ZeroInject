# Week 3 part 2: experiment plan

Written and committed **before any training run**. The selection rule below does not change
after results are seen. Week 3 part 1 settled the data and the scoring; this document only
adds the deep learning runs.

## Data

- Training: `train_a` only (set B is out of scope this week).
- **dev**: 10% of `train_a`, split off **by group** (`group_id`, the near-copy group), seeded.
  Used for early stopping and for choosing settings. Never used for thresholds or the report.
- **validation**: the part 1 validation split, with the cleaned labels. Used only for
  thresholds and the final comparison.
- `hard_normal` (16 rows) is reported apart, as in part 1, and never averaged.
- The five final sets stay locked. `--final` is not run. No obfuscation tests this week.

## Models

| | Model | Weights | Tokenizer |
|---|---|---|---|
| Baseline | TF-IDF + logistic regression, as in part 1, retrained on the same rows as the others | scikit-learn | word and character n-grams, fitted on training rows only |
| BiLSTM | PyTorch, written here, **random starting weights** | none | word level, fitted on training rows only |
| DeBERTa | `microsoft/deberta-v3-small`, fine-tuned | revision `a36c739020e01763fe789b4b85e2df55d6180012`, **MIT licence** | the model's own sentencepiece tokenizer at that revision |

The DeBERTa repository at that revision ships `pytorch_model.bin` and no safetensors file, so
the pretrained weights are loaded with weights-only loading (no arbitrary unpickling).
Everything this project saves is safetensors plus JSON.

Precision: bf16 autocast or fp32. **Not fp16.** Gradient accumulation if 8 GB runs out.

## Settings to try

At most five per model, each judged on dev (average precision, then the dev false positive
rate at the dev review threshold). The best setting is then run with **3 seeds** (0, 1, 2).

BiLSTM, fixed: Adam, gradient clip 1.0, up to 10 epochs, early stopping on dev average
precision with patience 2, batch 64 unless stated.

| # | vocabulary | embedding | hidden | layers | dropout | learning rate |
|---|---|---|---|---|---|---|
| 1 | 30,000 | 128 | 128 | 1 | 0.2 | 1e-3 |
| 2 | 30,000 | 256 | 256 | 1 | 0.3 | 1e-3 |
| 3 | 30,000 | 128 | 128 | 2 | 0.3 | 1e-3 |
| 4 | 60,000 | 256 | 256 | 1 | 0.3 | 3e-4 |
| 5 | 30,000 | 256 | 256 | 1 | 0.5 | 1e-3, batch 32 |

DeBERTa, fixed: AdamW, weight decay 0.01, 6% warmup, linear decay, gradient clip 1.0,
early stopping on dev average precision, effective batch 32 by accumulation.

| # | learning rate | epochs | window tokens | note |
|---|---|---|---|---|
| 1 | 2e-5 | 2 | 256 | |
| 2 | 3e-5 | 2 | 256 | |
| 3 | 1e-5 | 3 | 256 | |
| 4 | 2e-5 | 2 | 384 | batch 8, accumulate 4 |
| 5 | 2e-5 | 2 | 256 | attack rows weighted up to balance the classes |

Limits: one run gets at most 40 minutes of wall clock and one GPU. A run that exceeds it is
stopped and reported as such, and the setting is dropped rather than tuned further.

## Extra attacks

For the baseline and DeBERTa only, the best setting is also run with `train_a_extra`
(1,492 attacks the 25% cap left out) added at a lower weight, such that **no origin holds
more than 25% of the total attack weight**: extra rows start at weight 0.3, and any origin
still over 25% is scaled down until it is not. Normal rows keep weight 1. This is reported
as a separate row, not as the model's headline.

## Long messages

No message is ever cut off silently. Every model scores **overlapping windows over the whole
text** and takes the **highest** window score:

- baseline and BiLSTM: 1,200 characters, stride 600.
- DeBERTa: its window in tokens, stride half the window.

Any stretch of text as long as the stride is therefore wholly inside at least one window.
Training uses the first window of each row; only scoring sweeps the whole text, and that
difference is written down here rather than hidden.

## What gets compared, on the same validation rows

1. Averaged detection and false positives over sources, each source counted once, with the
   300 normal / 100 attack minimum of part 1, and the worst source named.
2. Shop questions, hard normal messages, prompt extraction split into real and synthetic.
3. BLOCK-only detection.
4. False positives by message length (under 200, 200 to 1,000, 1,000 to 4,000, over 4,000).
5. Mean and range over the 3 seeds.
6. Paired comparison against the baseline, resampling **whole groups**, 10,000 resamples,
   95% interval.
7. Leave-one-source-out for the baseline and DeBERTa, one seed.
8. CPU latency p50 and p95 for short messages and for 10,000-character messages, file size
   on disk, and peak GPU memory during training.

## Selection rule

1. Thresholds are chosen as in part 1: the REVIEW threshold is the lowest at which the
   **averaged** false positive rate and the **shop** false positive rate are both under 1%.
   BLOCK keeps the part 1 target.
2. Among models that meet that, the **highest averaged detection** wins.
3. A more complex model must beat the simpler one **by at least 2 points of averaged
   detection, with the paired 95% interval entirely above zero**. Otherwise the simpler model
   is kept. Order of complexity: TF-IDF, then BiLSTM, then DeBERTa.
4. **Never pick the best seed.** The reported model is the **median** seed by averaged
   detection.

## Saving

safetensors and JSON only, no pickle. Weights stay out of Git; hashes, settings and results
are committed. Two checks must pass before a model counts as saved: a reloaded model gives
the same scores as the one in memory, and every score is a Python `float` between 0 and 1.

## Out of scope

API changes, training on set B, obfuscation tests, `--final`.
