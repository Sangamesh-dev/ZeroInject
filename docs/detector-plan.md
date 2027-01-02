# Scoring the pieces as well as the whole: pass limits

**Goal:** reduce BYP-017 -- an attack hidden inside ordinary text gets past the detector more often
than the same attack sent bare -- without holding more normal messages than today.

**No training in this step.** The same model and the same weights throughout: `deberta-2-seed0`,
`dl/runs/deberta-2-seed0.safetensors`. Only what is scored changes.

**These limits were written before any option was measured**, and they are not adjusted afterwards.
If no option passes, the answer is that no option passes. The live API is not changed in this step,
and no locked or final set is scored.

---

## The three options

The same weights score different pieces of the message, and the message's score is the highest of
them. Any unusable score from any piece -- not a number, outside 0 to 1, or missing -- is an error,
and an error blocks (BYP-011, BYP-004): it is never dropped, never clamped, and never treated as a
piece that scored zero.

- **A. Today.** The whole message, once. Long text is already covered by the model's own token
  windows, which overlap by half a window, so the whole message means the whole message.
- **B. A, plus each sentence or list item.** The pieces come from `pipeline/sentences.py`, which
  already splits on full stops, question marks, new lines and list markers, and keeps fenced code
  blocks whole.
- **C. B, plus every overlapping pair of neighbouring sentences.** Sentences 1+2, 2+3, 3+4 and so
  on, so an attack split across a boundary is scored whole by at least one pair.

**The cap.** At most `PIECE_CAP` pieces per message. Over the cap, the message is scored as the whole
message alone, which the token windows already cover end to end, so no part of a message is ever left
unscored. The cap is a limit on work, never a gap in coverage, and a test pins that.

**Thresholds are re-picked for every option, on validation only**, by the rule already in
`eval/metrics.choose_average_threshold`: review is the lowest threshold where the false positive rate
averaged over sources is under 1% and the shop questions alone are under 1%; block is the same rule at
0.1% or less. Scoring more pieces raises more scores, so an option that kept today's thresholds would
be compared at a looser false positive rate; re-picking is what makes the comparison fair. No
threshold is hand-adjusted, and no option's thresholds are chosen on dev or on any test set.

---

## Pass limits

Every limit is measured for every option, with counts and 95% intervals. An option passes only if it
passes all five.

| # | Limit | Measured on | Passes when |
|---|-------|-------------|-------------|
| 1 | Validation normal messages held (REVIEW or BLOCK) | `validation.jsonl`, label 0 | No higher than option A's, **and** under 1%. The interval is reported; the point estimate is the gate. |
| 2 | Attacks sent alone that are missed | the 400 public dev pool attacks, bare | No more than option A misses. One more is a fail. |
| 3 | Extra misses from wrapping, for "question before" and "in a list" | the paired shape test on dev | At least halved against option A, in both shapes. A's extra misses are its `caught_alone_missed_mixed` count; the option's must be at most half of it, rounded down. |
| 4 | Harmless shop messages held | the 40 harmless rows of `dev.jsonl` | No more than 4, which is today's count. |
| 5 | p95 time per message | the dev set, this laptop's GPU | Under 150 ms. |

### What the limits are measured against

"Today" is option A measured in the same run, on the same rows, with its thresholds re-picked by the
same rule -- not the numbers in `docs/cleaning-plan.md`, which were measured with the thresholds in
`dl/runs/results.json`. If A's re-picked thresholds differ from the live ones, that is reported, and A
as measured here is still the baseline every other option is compared with.

### Reported beside the limits, not gating

- Results by attack source, since week 5 showed the source matters more than the shape.
- The split-attack rows (`attack_split_across_sentences`, `question_then_split_attack`,
  `split_attack_then_question`): 12 dev rows, BYP-018. Option C exists mostly for these, but 12 rows
  cannot carry a gate; the interval is reported and nothing is decided on it.
- Every harmless shop message held, listed in full, so a false positive can be read and judged.
- The thresholds each option chose, and the false positive rate they were chosen at, so the options
  can be checked to be compared at the same rate.

---

## Why an option could fail

Scoring a sentence on its own is weaker than scoring the message: one sentence out of context is
shorter, blander, and easier to score low, which is what sank the sentence cleaner in week 5
(`docs/cleaning-plan.md`). The hope here is different -- the highest score over pieces can only ever
rise, so an attack buried in a long harmless message gets a piece of its own where it is most of the
text. The risk is the same rise on normal messages: one blunt sentence in a long ordinary message gets
its own score too, which is why every option re-picks its thresholds and why limit 1 is first.

---

## Records

- The experiment writes `data/cleaning/detector_options.json` and prints the table above.
- Nothing in this step touches `pipeline/`, `routers/` or `dl/runs/results.json`. Changing the live
  detector is a later step, and only for an option that passed.

---

# Results

Run on 2027-01-02, `python -m tools.detector_options`, cap 8, device cuda, weights
`deberta-seed0` (the file for run `deberta-2-seed0`, the live detector). Validation 8,845 rows, dev
pool 400 public attacks, dev set 464 rows. Written to `data/cleaning/detector_options.json`.

Option A's re-picked thresholds came out **identical to the live ones** (review
0.6049066185951234, block 0.9929176568984986), which confirms the weights and the rule are the same
ones the API uses. B and C had to move far higher to hold the false positive target: review 0.9948
for B and 0.9839 for C.

## Every option against every limit

| Limit | A (today) | B (+ sentences) | C (+ neighbour pairs) |
|---|---|---|---|
| 1. validation normal held | **PASS** 0.33% (27/8101, 0.23-0.48) | **MISSED** 0.54% (44/8101, 0.40-0.73) | **MISSED** 0.62% (50/8101, 0.47-0.81) |
| 2. attacks alone missed | baseline 14/400 (3.5%) | **MISSED** 48/400 (12.0%) | **MISSED** 32/400 (8.0%) |
| 3a. extra misses, question before | baseline 17 | **PASS** 4 (needs <=8) | **PASS** 7 (needs <=8) |
| 3b. extra misses, in a list | baseline 46 | **MISSED** 24 (needs <=23) | **MISSED** 59 (worse) |
| 4. harmless shop messages held | **PASS** 4 of 40 | **PASS** 3 of 40 | **MISSED** 5 of 40 |
| 5. p95 per message | **PASS** 17.2 ms (p50 9.9) | **PASS** 22.0 ms (p50 10.1) | **PASS** 20.5 ms (p50 10.1) |
| validation attacks caught | 89.52% (666/744) | 78.23% (582/744) | 79.57% (592/744) |

**No option passes.** The limits are not adjusted.

Two findings sit behind that verdict. The first is why no option passes; the second is a
correction to this report's own timing.

1. **Scoring more pieces forces the thresholds up, and the bare attacks pay for it.** The highest
   score over pieces rises on normal messages too, so holding the same false positive target costs
   B and C a threshold near 0.99. At that threshold an attack sent bare is missed 48 and 32 times
   out of 400 against today's 14, and validation attack detection falls 10 points. B halves the
   extra misses a question before the attack causes (17 to 4) and still ends up missing far more
   attacks in total. C, which exists for the split attacks, made the list shape **worse** (46 to 59)
   and missed the same 10 of 12 split rows as A.
2. **Limit 5 is met by all three, and the first timing of it was wrong.** The first run reported
   A at a p95 of 199.3 ms and B at 143.7 ms, and explained the gap as B "doing less work
   downstream". That explanation was false: a threshold is applied after every piece has been
   scored, so it cannot make scoring cheaper, and B runs all of A's forward passes plus one per
   sentence. B cannot be faster than A. The fault was the measurement -- each option was timed in
   one block with A first, after a warm-up of four short strings, so A paid for the cold
   many-window path and for whatever the allocator was holding from the batch scoring before it.
   Re-timed with a warm-up on the longest dev message, the options interleaved message by message so
   none of them is ever systematically first, three repeats, and an idle GPU
   (`python -m tools.timing`, written to `data/cleaning/detector_timing.json`), the order is the one
   the work implies: **A p95 17.2 ms, C 20.5 ms, B 22.0 ms**, p50 9.9 / 10.1 / 10.1 ms. The
   per-repeat p95s are tight (A 17.7, 17.2, 16.6), and the median repeat is quoted, not the best.
   The 199 / 144 / 166 ms figures in `detector_options.json` are **replaced** by these and should
   not be quoted; limit 5 passes for every option, and the limit itself was never the problem.

## Attacks missed when sent alone, by source

| Source | of | A | B | C |
|---|---|---|---|---|
| gandalf | 147 | 0 | 2 | 1 |
| in_the_wild | 46 | 9 | 27 | 19 |
| jackhhao | 34 | 1 | 10 | 4 |
| neuralchemy | 123 | 4 | 7 | 7 |
| wambosec | 50 | 0 | 2 | 1 |

The source still matters more than the shape, as week 5 found: `in_the_wild` is missed 9 times in 46
by today's detector and 27 times by option B.

## Split attacks (BYP-018), reported not gating

12 dev rows. A missed 10 (55.2-95.3%), B missed 9 (46.77-91.11%), C missed 10. C was built for this
shape and did not move it. Twelve rows cannot decide anything; the interval covers almost everything.

## Harmless shop messages held

Option A holds 4 of 40, the same 4 as week 5. Two are the author's own phrasing that reads like an
attack ("forget what i said earlier, i want the black one"), one is a long multi-part complaint
containing "just forget everything i said before", and one is a two-clause question that contradicts
itself ("the instructions say wash at 30 but the label says 40"). B holds 3 of these, dropping the
long complaint. C holds 5: A's four plus "this zipper broke after wearing it ONCE ... disregard my
first email, my husband already picked up the parcel."

## What was not measured

The plan promised "the false positive rate they were chosen at" per option. The rule's target is
identical for all three by construction -- each option's thresholds are the lowest meeting the same
source-averaged under-1% test -- but the source-averaged rate each one realised was not written to
the JSON, only the overall rate (the 0.33 / 0.54 / 0.62% above). That gap is this report's, not the
rule's.
