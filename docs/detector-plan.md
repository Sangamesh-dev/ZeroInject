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
