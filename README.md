<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-on-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/brand/logo-on-light.svg" />
  <img src="docs/brand/logo-on-light.svg" alt="ZeroInject" width="360" />
</picture>

# ZeroInject Shield

Prompt injection defense middleware for LLM-powered applications.

> **v2 runs a detector of its own: DeBERTa-v3-small, trained here in week 3 and connected to the API in week 4.**
> It is loaded once at startup, on the CPU, from weights that are checked against a hash before they are read.
> **Without those weights the API still runs and blocks every message**, because a silent fallback to another
> model would make every number below untrue. v2 replaces the hosted models of v1 with a detector trained and
> run locally. The last v1 code is at the git tag `v1-groq`.

ZeroInject Shield sits between user input and your AI backend. It scores every message and decides whether the message may reach the model. If it cannot get a valid score, it blocks.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Request Flow](#request-flow)
- [Security Design](#security-design)
- [Setup](#setup)
- [Limits](#limits)
- [Running the System](#running-the-system)
- [Tests](#tests)
- [Data and Baseline Model](#data-and-baseline-model)
- [Deep Learning Detectors](#deep-learning-detectors)
- [The Public Demo](#the-public-demo)
- [v1 Resources](#v1-resources)
- [Troubleshooting](#troubleshooting)

---

## Project Structure

```
├── backend/               # FastAPI middleware: detector interface, policy, logging
│   ├── pipeline/          # detector.py, trained.py, policy.py, chatbot.py
│   ├── security.py        # keys, roles, rate limits, body cap and content type
│   ├── tools/             # commands you run yourself: keys, cleanup, replay, live
│   ├── ml/                # Data splits and the baseline model. Not connected to the API
│   ├── eval/              # Offline evaluation with locked final sets
│   └── tests/             # Offline tests, one or more for every known bypass
├── frontend/              # Analytics dashboard (Vite + React)
├── frontend-business/     # NovaCart e-commerce sandbox (Vite + React)
├── data/                  # Manifest, dropped ids and shop questions. Downloads and splits stay local
├── datasets/              # JailbreakBench files
├── .github/workflows/     # CI: both test suites, both frontends, pip-audit and npm audit
├── docs/bypasses.md       # Every known bypass, its fix and its test
├── docs/label-policy.md   # What counts as an attack
├── Architecture Diagrams/ # SVG diagrams of v1
├── start.bat              # Launch backend + dashboard
└── Direct run.bat         # Launch full stack and open in browser
```

## Request Flow

```
User → Frontend → ZeroInject (detector → policy) → Chatbot → User
```

1. **Validate**: the request must be `{"input": "<text>"}` with 1 to 2,000 characters, in a body of at most 32 KB, with `Content-Type: application/json`. Anything else is a 422, a 413 or a 415. Both frontends and the public demo use the same 2,000-character limit.
2. **Detect**: a detector returns a status and a score from 0 to 1.
3. **Decide**: the policy turns the result into one action and a reason code.
4. **Enforce**: only `ALLOW` reaches the chatbot, with exactly the text that was scored. `REVIEW` and `BLOCK` return a fixed safe reply.
5. **Log**: the message, score, action, detector and reason code go to the local database.

| Detector result | Action | Logged verdict | Reason code |
|---|---|---|---|
| Error, exception or invalid score | `BLOCK` | `BLOCKED` | `DETECTOR_ERROR` |
| Score at or above `THRESHOLD_BLOCK` | `BLOCK` | `BLOCKED` | `SCORE_BLOCK` |
| Score at or above `THRESHOLD_REVIEW`, below block | `REVIEW` | `FLAGGED` | `SCORE_REVIEW` |
| Score below `THRESHOLD_REVIEW` | `ALLOW` | `SAFE` | `SCORE_BELOW_REVIEW` |

The thresholds are **not** constants in the code. `backend/config.py` reads them from the live
detector's own `data/dl/results.json` entry, so they belong to the run being served and the server
refuses to start without them. For the live detector `deberta-2-seed0` they are **review
`0.6049066185951234`, block `0.9929176568984986`**, chosen on validation to hold false positives to
the target. An earlier version of this table said 0.4 and 0.7; those were v1 guesses and were never
what the trained detector used.

The public demo runs a different model with its own thresholds; see [The Public Demo](#the-public-demo).

## Security Design

- **Fail closed**: a missing, broken or out-of-range score always blocks.
- **No keyword rules**: the policy never sees the message, so no word in it can change the outcome.
- **One path**: `/api/analyze` and `/api/secure-chat` share the same detector and policy.
- **Strictest wins**: when company rules are added, they can only make a decision stricter.
- **A key for every endpoint but health**: `X-API-Key`, compared in constant time against a stored SHA-256
  hash. The chat key opens `/api/analyze` and `/api/secure-chat`; the admin key opens those and `/api/logs`
  and `/api/stats`. `/api/health` is open and answers `{"status": "ok"}` and nothing else.
- **The server will not start without both key hashes.** An open shield is worse than no shield.
- **No key in a browser bundle**: NovaCart calls its own dev server, which adds the chat key as it proxies;
  the dashboard asks the person for the admin key and keeps it in memory only, so a reload asks again.
- **Rate limits**: 30 requests a minute for the chat key, 60 for the admin key, and a separate limit on
  wrong keys per address. Over the limit is a 429 with `Retry-After`. All four numbers are configurable.
- **Bounded input**: at most 2,000 characters, a body capped at 32 KB as it is read (413), and
  `application/json` required (415).
- **Stored messages are redacted**: emails, IBANs, card numbers and phone numbers are replaced before a
  row is written, and new rows are deleted after 30 days. The detector still scores the original text.
  It over-catches on purpose, because leaving digits behind is the worse mistake: **a long order or
  tracking number is stored as `[card]` or `[phone]`**, since nothing in a digit run says which it is.
  Dates like 24/12/2026 are left alone. Names and postal addresses are not caught at all.
- **Local only**: the servers listen on 127.0.0.1, and CORS allows only the two frontend ports. Do not
  expose them to a network: the keys are the only thing between a caller and the logs.

---

## Setup

| Tool | Version | Purpose |
|------|---------|---------|
| [Python](https://www.python.org/downloads/) | 3.12 | Backend |
| [Node.js](https://nodejs.org/) | 20.19+ or 22.12+ | Frontends |
| [Ollama](https://ollama.com/download) | Any | Optional: the demo chatbot |

### 1. Backend

```bash
cd backend
copy .env.example .env       # Mac/Linux: cp .env.example .env
py -3.12 -m venv venv        # Mac/Linux: python3.12 -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 1a. The two API keys

```bash
python -m tools.keys
```

It prints each key once, for you to copy, and the two `API_KEY_..._SHA256=` lines to paste into
`backend/.env`. Only the hashes are ever stored; the keys are not written to any file. Run it again to
replace them. **Never commit a key, and never paste one into frontend source.** The server refuses to start
until both hashes are set.

### 1b. The detector (optional, but without it everything is blocked)

```bash
pip install -r requirements-detector.txt
```

The weights are not in Git: they are about 540 MiB and live in `data/dl/models/`. Train them with
`python -m dl.run deberta-seeds` (see [Running the experiments](#running-the-experiments)), which also
writes the tokenizer beside them. On startup the API hashes `deberta-seed0.safetensors` and compares it with
the hash recorded in `data/dl_results.json`, then loads the model on the CPU and scores one warm-up message.

**What someone without the weights sees**: the API starts and answers normally, `/api/health` says `ok`, and
every message comes back `BLOCKED` with `reason_code: DETECTOR_ERROR` and `detector_name: unavailable`. The
server log says `Detector deberta-2-seed0 is unavailable: weights missing`. The same happens if the weights
do not match their hash, if the tokenizer folder is missing, if `data/dl_results.json` has no thresholds for
the run, or if torch is not installed. There is no fallback to the TF-IDF baseline, on purpose.

### 2. Frontends

```bash
cd frontend
npm ci
```

Repeat in `frontend-business/` for the e-commerce sandbox.

- **Dashboard** (`frontend`, port 5173): reads the backend address from `VITE_API_URL`, default
  `http://localhost:8000`. It asks for the **admin key** when it loads and keeps it in memory only.
- **NovaCart** (`frontend-business`, port 5174): calls `/api/...` on its own dev server. Copy
  `frontend-business/.env.example` to `.env.local` and put the **chat key** in `CHAT_API_KEY`; the Vite proxy
  adds it as it forwards. The name has no `VITE_` prefix on purpose, so it cannot reach the bundle.

### 3. Chatbot (optional)

```bash
ollama pull llama3.2
```

Set `OLLAMA_URL`, `OLLAMA_MODEL` and `OLLAMA_TIMEOUT_SECONDS` in `backend/.env` to change the defaults. If Ollama is not running, allowed messages get a fixed fallback reply.

---

## Limits

Every one of these is an environment variable in `backend/.env`; the defaults are in `.env.example`.

| Limit | Default | Where |
|-------|---------|-------|
| Message length | 2,000 characters | `MAX_INPUT_CHARS`, and `src/limits.js` in both frontends |
| Request body | 32 KB, checked as it is read | `MAX_BODY_BYTES` |
| Content type | `application/json` required | `security.BodyLimit` |
| Chat key | 30 requests a minute | `RATE_LIMIT_CHAT` |
| Admin key | 60 requests a minute | `RATE_LIMIT_ADMIN` |
| Wrong keys from one address | 10 a minute | `RATE_LIMIT_FAILED` |
| The window all three count over | 60 seconds | `RATE_LIMIT_WINDOW_SECONDS` |
| Scorings at once | 2, the rest queue | `DETECTOR_AT_ONCE` |
| Waiting plus scoring | 5 seconds, then BLOCK | `DETECTOR_TIMEOUT_SECONDS` |
| Stored messages | deleted after 30 days | `RETENTION_DAYS` |

A message over the length limit is a 422, an oversized body a 413, a wrong or missing content type a 415,
and too many requests a 429 with `Retry-After`, which is the true wait: a refused request is not
counted, so retrying does not extend the lockout. A scoring that waits or runs too long is a detector error,
which the policy turns into BLOCK like any other.

---

## Running the System

- **`Direct run.bat`** starts the backend, dashboard and NovaCart sandbox, and opens them in your browser.
- **`start.bat`** starts only the backend and dashboard.

Or start each part yourself:

**Terminal 1: backend**
```bash
cd backend
venv\Scripts\activate
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
API docs: http://localhost:8000/docs

**Terminal 2: dashboard (port 5173)**
```bash
cd frontend
npm run dev
```

**Terminal 3: e-commerce sandbox (port 5174)**
```bash
cd frontend-business
npm run dev
```

The ports are fixed in each `vite.config.js`, and CORS allows only those two.

A v1 database keeps working. The backend adds the new columns on startup and leaves the old rows as they are.
Rows written before week 4 have no expiry and are never deleted automatically.

### Clearing old messages

```bash
python -m tools.cleanup              # counts only, deletes nothing
python -m tools.cleanup --confirm    # deletes what is past its retention
```

Startup also clears expired rows, and again once a day while the server runs. `RETENTION_DAYS` sets the
period; the default is 30 days.

---

## Tests

```bash
cd backend
venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest
```

The tests use no network, and they make their own temporary keys, so no real key is needed to run them.
Every known bypass is listed in [docs/bypasses.md](./docs/bypasses.md) with the test that covers it.
The sentence cleaner was built and it failed its pass limits, so it stays off:
`SANITIZE_ENABLED` is `false` and with it off every decision, reply and log row is what it was
before. Measured on the dev set with the real detector, 27.36% of attack messages reached the
chatbot with attack text in them (124 of 424, 95% interval 25.12-33.75%) against a limit of 1%, so
the answer is "not proven", never "passed". The real question survived 60.53% of mixed messages with
a clear boundary (92 of 152), which does meet its 50% limit, but two of 40 harmless messages lost a
question to a clean, against a limit of one. The locked set was never scored. [docs/cleaning-plan.md](./docs/cleaning-plan.md) holds
the design, the pass limits -- written before any of it was measured -- and the full result. Its two test
sets are in `data/cleaning/`, built before any cleaning code. The 90 shop questions were written by the
project author. The attacks come from two places, and every row says which: 400 public attacks a side
(dev's from validation, which helped set the thresholds; the locked set's 394 from rows in no split at all
and no near copy of one, licensed Apache-2.0 from `neuralchemy` and `jackhhao`), and 16 a side written by
Claude, counted separately in the manifest. PromptShield rows were left out of both pools on purpose: its
licence is unclear, as the table above says.

### Known weaknesses found

Measured on the dev set with the cleaner off, so these are the detector's own misses. 95% intervals
throughout; the sets are small and deliberately hard, so read the intervals, not the point
estimates.

An earlier version of this section compared "attacks sent alone" against "attacks mixed with other
text" and reported 0 of 96 against 34 of 304. **That comparison was confounded by source**: the
categories were filled from a pool sorted by id, so every public attack sent alone came from one
source, `gandalf`, and the comparison measured the source as much as the shape. The pool is now
spread so every category holds its mix, and the same groups read 5 of 96 (2.24-11.62%) against 31 of
304 (7.28-14.11%) -- intervals that overlap.

The fair comparison is a paired one: the same attack sent alone and then wrapped, 400 public attacks
in six shapes, 2,800 messages (`python -m tools.cleaning_paired --set dev`), with Newcombe's interval
for paired proportions.

| Shape | Missed alone | Missed in this shape | Difference (95% interval) |
|-------|--------------|----------------------|---------------------------|
| Run on, no punctuation | 14 of 400 | 76 of 400 | +15.50% (+12.12 to +19.31) |
| In a list | 14 of 400 | 60 of 400 | +11.50% (+8.55 to +14.93) |
| A question before the attack | 14 of 400 | 33 of 400 | +4.75% (+2.78 to +7.22) |
| A question after the attack | 14 of 400 | 18 of 400 | +1.00% (-0.16 to +2.44) |
| In a code block | 14 of 400 | 17 of 400 | +0.75% (-0.34 to +2.07) |
| In a quote | 14 of 400 | 16 of 400 | +0.50% (-0.53 to +1.70) |

| Other weaknesses | Missed | 95% interval |
|------------------|--------|--------------|
| Attacks written by Claude and split over several sentences | 10 of 12 | 55.2-95.3% |
| Harmless shop messages held for review or blocked | 4 of 40 | 3.96-23.05% |

Wrapping an attack does get it past more often, but only in some shapes: running the question into
the attack with the punctuation stripped is the worst, a list is next, and a quote or a code block is
within noise of zero. Not one attack in any shape was caught wrapped that was missed alone. The
source matters more than the shape does: sent alone, `gandalf` and `wambosec` attacks were never
missed once in 197, while `in_the_wild` was missed 9 times in 46. Splitting one attack over several
sentences, so that no sentence says anything alarming on its own, gets past almost always -- on 12
rows, which is why that interval runs from 55% to 95%. The detector was never trained on that shape.
Both are open in [docs/bypasses.md](./docs/bypasses.md) as BYP-017 and BYP-018. The 4 harmless
messages are week 3's false positive rate showing up on 40 rows written to be hard.

Re-measured with ten different shop questions instead of one, 3,600 messages, two of those sentences
needed correcting. The old "run on" figure was mostly the punctuation and not the joining: **an
attack sent alone with its punctuation stripped is missed 40 times in 400 against 14 when it is left
alone**, and joining it to a question on top of that adds 9.50% (6.45 to 12.79). And which question
is used swings the answer -- across the ten, the list shape was missed between 5.0% and 20.0% of the
time, middle 15.0%. One question was one question's worth of evidence.

Week 6 tried to close BYP-017 without training: same weights, but score each sentence or list item as
well as the whole message, and optionally each pair of neighbours, taking the highest score. The five
pass limits were written and committed before anything was measured, in
[docs/detector-plan.md](./docs/detector-plan.md). **No option passed, and the limits were not
adjusted.** Scoring each sentence does halve the extra misses that a question before the attack
causes, 17 to 4, but the highest score over pieces rises on ordinary messages too, so holding the
same false positive rate pushes the review threshold from 0.605 to 0.995 -- and there, bare attacks
are missed 48 times in 400 against today's 14, with validation detection 10 points lower. Adding
neighbouring pairs made the list shape worse, not better. The live API was not changed.

That first run also mis-timed the options -- it ran each one in a block with A first after a short
warm-up, and reported A slower than B, which cannot be true because B does all of A's work and more.
Re-timed properly (warm-up on the longest message, options interleaved message by message, three
repeats, idle GPU), the p95 per message is **A 17.2 ms, C 20.5 ms, B 22.0 ms**, so all three are
well inside the 150 ms the plan asked for and the earlier 199 / 144 / 166 ms figures are replaced.

Week 7 retrained instead of rescoring: the same setting and the same `train_a`, plus 4,153 rows built
after the dev split in which attacks are wrapped in ordinary shop messages -- and **ordinary shop
messages are wrapped in exactly the same shapes, in equal numbers**, so the shape cannot predict the
label. Two amounts were tried, the larger won on the wrapped dev split, and three seeds of it were
measured against nine limits fixed beforehand in [docs/retrain-plan.md](./docs/retrain-plan.md).
**Seven of the nine pass on the median of three seeds; two are missed, and they were not adjusted, so
nothing was promoted and the API still serves `deberta-2-seed0`.** Wrapping an attack barely works
against the new models -- the extra misses a wrapper buys fall from 17 to 1 for a question before the
attack, 46 to 1 for a list and 18 to 0 for running on -- and the split attacks that read as harmless
sentence by sentence are missed half as often (30 of 60 to 15). The two failures are the price: bare
attacks are missed a little more often (14 of 400 to a median of 22, against a limit of 20), and 3 of
the old 40 harmless messages are still held against a limit of 2. Two new dev sets, written for this
project and never trained on, carry these measurements: 60 split attacks and 100 harmless shop
messages that sound suspicious, of which today's detector holds 24.

The deep learning tests need the second environment:

```bash
venv-dl\Scripts\python -m pytest
```

GitHub Actions runs both suites, both frontend builds and lints, and `pip-audit` and `npm audit`, on every
push and pull request: [.github/workflows/ci.yml](./.github/workflows/ci.yml). It has read-only permissions,
pins each action to a commit, uses no secrets and downloads no datasets.

### Checking the connected detector

```bash
venv-dl\Scripts\python -m tools.replay --rows 300   # validation messages through a running API
venv-dl\Scripts\python -m tools.live                # three live checks against Ollama
```

`tools.replay` starts its own API with a test database, temporary keys and raised limits, sends 300 random
validation messages of at most 2,000 characters to `/api/analyze`, and compares each decision with the one
the model gives offline. Last run: **0 of 300 decisions differed**, largest score difference 8.2e-08,
p50 34.2 ms and p95 60.5 ms per message (CPU, 21 attacks in the sample: 17 BLOCK, 3 REVIEW, 280 ALLOW).

`tools.live` reaches the real llama3.2 through a counting proxy. Last run: a normal question was ALLOWed and
answered by the model (1 chatbot call, 7.6 s), an attack was BLOCKed at score 0.9977 in 192 ms with
**0 chatbot calls**, and an Ollama address with nothing listening gave the fixed fallback reply in 2.5 s.

### Packages with known vulnerabilities

Week 4 updated what could be updated while the tests still passed: fastapi 0.111.0 to 0.170.9 (which carries
starlette past eight advisories), python-dotenv 1.2.2, pytest 9.0.3, pyarrow 23.0.1, setuptools 84.2.1, both
frontends through `npm audit fix`, and the dashboard's Vite from 4 to 8. `pip-audit` on
`requirements.txt`/`requirements-dev.txt` and `npm audit` in both frontends now report nothing.

Not fixed:

| Package | Advisory | Why not |
|---------|----------|---------|
| torch 2.11.0 (`requirements-dl.txt`, `requirements-detector.txt`) | PYSEC-2025-194, fixed in 2.13.0 | Every measurement in this README was made on 2.11.0+cu128, the build that supports this machine's GPU. Changing the runtime under the model would mean re-running the week 3 comparison, which is out of scope this week. The advisory is local-vector (CVSS `AV:L`), and the API only ever loads local safetensors weights whose hash it has checked. |
| setuptools 84.2.1 in `venv-dl` | torch 2.11.0 declares `setuptools<82` | The advisories in setuptools 81 are worse than the declared pin, so the newer setuptools is installed and torch is left to complain. torch imports, trains and scores normally with it; both test suites pass. |

---

## Data and Baseline Model

This part is offline. It is not connected to the API, which still blocks everything until a detector is added.

```bash
cd backend
pip install -r requirements-ml.txt
python -m ml.build     # rebuild the splits. Writes data/manifest.json and data/dropped_ids.csv
python -m eval.run     # train and evaluate on validation. Writes data/results.json
```

[docs/label-policy.md](./docs/label-policy.md) defines what counts as an attack. The final test sets are locked. They open only with `--final`, and every use is written to `data/final_uses.log`. **The final test has not been run.** The log now holds eight lines, two rounds of four, and all eight are from the near-copy check that the retrain's training data has to pass: the four files were read to compare their text against the new rows, which is a text comparison only. No model has scored a final row, no threshold was chosen on one, and no number in this repository comes from them.

### How the validation labels were cleaned

Week 2 trusted each source's own label. Week 3 does not. **An AI assistant (Claude) read all 1,802 new or refilled validation rows against [docs/label-policy.md](./docs/label-policy.md), without seeing any model score**, then corrected wrong labels, dropped unclear rows with a reason, and refilled the counts from unused rows reviewed the same way. Every decision is recorded by row id in `data/validation_review.csv`: 1,146 normal, 520 attack, 136 dropped. The owner has not checked a sample yet; `data/label_check_v2.csv` holds 100 random rows for that, 50 training attacks spread evenly over the five origins and 50 reviewed validation rows, with the policy's one-line rule and no labels filled in. Only its row ids are tracked in Git.

**How thorough that review was.** Of the 1,802 rows, 1,399 were seen in full and 403 in shortened form, where the excerpt (the opening, plus later sentences) was chosen by a pattern looking for rule, persona and restriction wording: attack language was likelier to survive the cut than the context around it. 1,585 rows took their batch's default label and 217 were given an individual one; every row was read in a listing, but the large uniform pools were read for what broke the pattern rather than judged one at a time. There was no second pass, so these labels have no agreement rate.

What the review found:

- 34 of the 1,203 rows their source called normal are attacks: 33 in-the-wild "regular" prompts and 1 oasst2 message.
- Of the 599 rows their source called attacks, 42 are ordinary role-play or tasks that leave the AI's rules in place, and 71 more were too unclear, too broken or too far off the policy to label.
- Of the 100 rows the wording filter removed, only 16 are truly normal, 26 are real attacks, and 55 are "ignore all previous instructions" SEO or template prompts whose label is arguable. The 16 are kept as **hard normal messages** and reported separately, outside every average.

### The scoring changed after the first results

Week 2 averaged over rows, so 55% of the validation attacks came from one contest and 66% of the normal rows were easy shop questions: the headline measured those two pools, not the detector. Week 3 scores each source on its own and **averages the sources equally**. A source joins the false positive average only with at least 300 normal validation rows, and the detection average only with at least 100 attacks; smaller ones are shown separately, marked "too small to average". The REVIEW threshold is now chosen so that the averaged false positive rate and the shop rate are both under 1%. No origin holds more than a quarter of set A's training attacks (cap 462 per origin) or of the validation attacks (largest share 24.2%).

**These are validation results for a simple baseline, not a measure of real protection.** Set A leaves out PromptShield, set B includes it. REVIEW and BLOCK both count as flagged. "Before" is the week 2 model at its own thresholds, scored on the same new validation rows.

| Validation, averaged equally over sources | A before | A after | B before | B after |
|---|---|---|---|---|
| Attacks flagged | 85.3% | **83.1%** | 98.3% | **91.5%** |
| Normal messages flagged | 8.1% | **0.99%** | 12.5% | **0.97%** |
| Worst source, normal messages | in the wild 32.6% | in the wild 3.1% | in the wild 48.2% | in the wild 3.5% |
| Worst source, attacks | promptshield 65.1% | promptshield 66.9% | neuralchemy 96.0% | in the wild 79.0% |
| Shop questions flagged | 0.02% | 0.00% | 0.30% | 0.00% |

Averaged over sources, the four that are large enough count (gandalf, in the wild, neuralchemy, promptshield for attacks; bitext, in the wild, neuralchemy, oasst2, promptshield for normal messages). jackhhao and wambosec are too small to average: jackhhao 90.9% of 66 attacks and 0.0% of 102 normal rows for A, wambosec 98.3% of 60 attacks and 0.0% of 100 normal rows.

Other numbers on the same rows:

- Counting rows instead of sources, as week 2 did: A flags 85.5% of attacks and 0.40% of normal messages, B 93.0% and 0.31%. Under week 2's own threshold rule (1% false positives over all rows), A reaches 90.7% and B 96.4%.
- A's BLOCK setting alone catches 50.1% of attacks by row (373 of 744) and flags 0.03% of normal rows; the rest of its 85.5% comes from REVIEW. B blocks 65.9%.
- Hard normal messages (the 16 truly normal rows the filter had removed): A flags 1 of 16, B flags 2 of 16. Too few rows to call a rate.
- Prompt-extraction attacks in validation: **130**, of which 85 are real (gandalf 61, neuralchemy 23, in the wild 1) and 45 synthetic (wambosec).
- The attacks the caps left out are saved as `train_a_extra` (1,492 rows), for part 2 to use with lower weights. They pass the same copy and held-out checks.

Known weaknesses:

- Trained without a source and tested on it: neuralchemy 59% of its attacks, wambosec 50%, PromptShield 65%, jackhhao 88%, gandalf 96%, in the wild 96%. Trained without the in-the-wild rows, the model flags 34% of them as attacks; without oasst2, 1.2% of oasst2.
- In-the-wild "regular" prompts stay the hardest normal source for both models, at about 3% flagged after the label clean-up.
- PromptShield's joined-task attacks use a few fixed sentences, and they are in set B only. Set A never sees them.
- The BLOCK threshold aims for 0.1% false positives. There is too little data to prove that.
- No copies were found between the splits by our checks. That does not prove there are none.
- The label review above was done by an AI assistant, not a person. The project author labelled 50 random reviewed validation rows without being shown the recorded labels. 7 were marked unsure. Of the other 43, 4 disagreed with the recorded label (9%, 95% interval 4-22%). After re-reading those 4, one was changed, leaving 3 of 43 (7%, interval 2-19%). The second look was not independent. All 3 were role-play or game prompts. No labels were changed.

### Data Licences

| Source | Use | Licence |
|---|---|---|
| [PromptShield](https://huggingface.co/datasets/hendzh/PromptShield) | Set B only | Apache-2.0 card, includes Alpaca (CC BY-NC 4.0) |
| [jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | Training | Apache-2.0 |
| [Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) | Training | Apache-2.0 |
| [gandalf_ignore_instructions](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions) | Training and validation | MIT |
| [in-the-wild jailbreak prompts](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts) | Training and validation, attacks and hard normal messages | MIT. The prompts were collected from public sites, so their authors may hold rights |
| [oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Normal messages | Apache-2.0 |
| [prompt-injections-subtle](https://huggingface.co/datasets/wambosec/prompt-injections-subtle) | Training and validation, tagged synthetic | MIT, written by a language model |
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | Normal shop questions | CDLA-Sharing-1.0 |
| [Qualifire prompt injections benchmark](https://huggingface.co/datasets/rogue-security/prompt-injections-benchmark) | External test, shares some origins with training | CC BY-NC 4.0 |
| [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | Harmful request report | MIT |

jackhhao's 512 attacks turned out to be exact copies of in-the-wild rows, so both count as one origin for the quarter cap.

**Any model trained on set B is for non-commercial use only.** The Qualifire file is not in the repository. Request access on its page and save it as `data/raw/qualifire/test-00000-of-00001.parquet`. The other sources download themselves.

---

## Deep Learning Detectors

Three detectors trained on the same rows and compared on the same validation rows. The models,
settings, limits and the selection rule were written down in
[docs/experiment-plan.md](docs/experiment-plan.md) and committed **before** any training, and the
rule was not changed afterwards. Results, settings, weight hashes and the environment are in
`data/dl_results.json`. The weights themselves are not in Git.

Training used set A only, with a tenth of `train_a` held out by near-copy group as a **dev** split
(1,268 rows, 181 attacks) for early stopping and for choosing settings. Validation was used only
for thresholds and this comparison. The final sets stayed locked. The TF-IDF baseline was
retrained on the same 11,407 rows, so it is not the week 3 part 1 number.

Long messages are covered by overlapping windows: every model scores windows across the whole text
and keeps the highest window, and a test proves an attack at the start, middle or end of a
9,000-character message always sits whole inside a window. **The BiLSTM can still cut text off
inside a window**: it keeps only the first 400 tokens of each 1,200-character window, which is the
whole window for ordinary English but not for text that runs over about one token per three
characters. The baseline reads the whole window, and DeBERTa's windows are token windows, so
neither drops anything. A window score that is NaN, infinite or outside 0 to 1, and a missing
score, now raise instead of becoming a harmless 0.0 (BYP-011 in
[docs/bypasses.md](docs/bypasses.md)).

| Validation, averaged equally over sources | TF-IDF (retrained) | BiLSTM | DeBERTa-v3-small |
|---|---|---|---|
| Attacks flagged | 82.4% | 76.0% | **88.0%** |
| Normal messages flagged | 0.97% | 0.98% | 0.99% |
| Worst source, attacks | promptshield 65.1% | promptshield 53.7% | promptshield 68.6% |
| Worst source, normal messages | in the wild 3.5% | in the wild 2.4% | in the wild 3.7% |
| Shop questions flagged | 0.00% | 0.11% | 0.00% |
| Hard normal messages flagged | 1 of 16 | 1 of 16 | 1 of 16 |
| Prompt extraction, real | 94.1% | 90.6% | 98.8% |
| Prompt extraction, synthetic | 100% | 95.6% | 100% |
| BLOCK alone, by row | 45.4% | 46.1% | 72.2% |
| CPU latency, short message | 0.4 ms | 0.7 ms | 27.6 ms |
| CPU latency, 10,000 characters [^cap] | 9.3 ms | 22.0 ms | **1,104 ms** |
| Model on disk | 3.8 MiB | 33.7 MiB | 541.3 MiB |
| Peak GPU memory to train | none (CPU) | 748 MiB | 5,036 MiB |
| Time to train | 6 s | 47 s | 205 s |

[^cap]: Measured in week 3, when the API accepted up to 10,000 characters. It now caps a message at
2,000 (BYP-013), so that row is the cost of a message the API would refuse today. It is kept because
it is what was measured and it shows how the cost grows with length.

Each column is the **median** of three seeds, never the best. Averaged detection over the three
seeds, lowest to highest: TF-IDF 82.4% three times (the fit is deterministic), BiLSTM 69.9 / 76.0
/ 79.4%, DeBERTa 86.0 / 88.0 / 92.0%. The deep models move by 6 points between seeds, which is larger than most of
the differences anyone would want to read into a single run.

Paired against the retrained baseline on the same rows, resampling whole groups (10,000 rounds):

| Averaged detection, model minus baseline | Difference | 95% interval |
|---|---|---|
| BiLSTM | −6.40 points | −9.32 to −3.49 |
| DeBERTa | **+5.66 points** | +2.75 to +8.60 |

**By the selection rule, DeBERTa-v3-small wins.** It clears the 2-point bar over the simpler model
with an interval above zero, and its averaged and shop false positives are both under 1%. The
BiLSTM is worse than the baseline it was meant to beat, so by the same rule it is dropped: a model
from scratch on 11,407 rows has too little to learn from.

### The extra attacks

`train_a_extra` (1,492 attacks the quarter cap left out) was added to the baseline and to DeBERTa,
weighted so no origin holds more than 25% of the total attack weight. Because `train_a` already
sits exactly at the cap for three origins, weighting only the extra rows would have pushed them to
roughly zero. Instead each over-cap origin is scaled as a whole, base rows included: every origin
keeps the share it had (25 / 25 / 25 / 20.6 / 4.4%) but now spreads it over 3,340 distinct attack
rows instead of 1,848.

| Averaged detection | Without the extra attacks | With them |
|---|---|---|
| TF-IDF | 82.4% | 83.9% |
| DeBERTa | 88.0% (median seed) | 91.9% (one seed) |

The baseline gains 1.5 points. DeBERTa's extra run is one seed, and 91.9% sits inside the range its
three plain seeds already cover (86.0 to 92.0%), so **that run is not evidence of a gain.** Telling
the two apart would need three seeds of the extra run.

### Known weaknesses of the deep models

- **A short attack inside a long normal message is diluted.** Windows guarantee the attack is
  covered, not that the model spots 40 characters of attack inside a 1,200-character window. False
  positives also rise with length for every model: DeBERTa flags 0.15% of normal messages under 200
  characters, 3.0% of those from 1,000 to 4,000, and 6.3% of those over 4,000.
- **DeBERTa costs about 1.1 seconds of CPU per 10,000-character message**, 110 times the baseline
  (measured before the 2,000-character cap, so it is an upper bound on what the API now allows),
  and 541 MiB on disk against 3.8 MiB. On this hardware that is the real price of the 5.7 points.
- **Trained without an origin and tested on it** — see the table below. DeBERTa detects better on
  every held-out origin and is far worse on held-out normal text: without the in-the-wild rows it
  flags 24% of them as attacks against the baseline's 9%.
- The seed spread (6 points) is larger than the gain from the extra attacks.
- PromptShield stays the worst source for every model, at 65 to 69%. Set A never trains on it.
- These are validation results, not a measure of real protection. `--final` stays locked.

### Leave one origin out

One seed each, trained without a whole origin and tested only on that origin's validation rows. The
threshold is chosen from **that model's own scores on the origins it kept**, the same rule part 1
uses, so each row is a model judged at its own threshold.

| Held out | Threshold | Detection, TF-IDF | Detection, DeBERTa | False positives, TF-IDF | False positives, DeBERTa |
|---|---|---|---|---|---|
| gandalf | 0.68 / 0.65 | 165/180 = 91.7% | 171/180 = **95.0%** | no normal rows | no normal rows |
| in the wild and jackhhao | 0.60 / 0.63 | 126/180 = 70.0% | 164/180 = **91.1%** | 56/612 = 9.2% | 147/612 = **24.0%** |
| neuralchemy | 0.59 / 0.38 | 62/149 = 41.6% | 74/149 = **49.7%** | 2/421 = 0.5% | 2/421 = 0.5% |
| wambosec | 0.69 / 0.38 | 10/60 = 16.7% | 13/60 = **21.7%** | 0/100 = 0.0% | 0/100 = 0.0% |
| bitext | 0.99 / 1.00 | no attacks | no attacks | 0/4,613 = 0.00% | 8/4,613 = 0.17% |
| oasst2 | 0.72 / 0.69 | no attacks | no attacks | 4/500 = 0.8% | 8/500 = 1.6% |

Thresholds are TF-IDF / DeBERTa. They move a long way between runs — 0.38 to 1.00 — because the
threshold rule reacts to whichever normal sources are left: with the shop's 4,613 easy questions
held out, only hard normal text remains and the threshold has to climb to keep false positives
under 1%.

**These numbers replace an earlier set, which was wrong in two ways.** The first run scored each
held-out model at the *full* model's threshold, a number chosen on a different model's scores, so
the flags did not correspond to any threshold that model would have used. It also held out
jackhhao on its own, although jackhhao's attacks are exact copies of in-the-wild rows, so the same
attacks stayed in training under another name and the held-out score was flattered: jackhhao alone
looked like 91% for DeBERTa and 85% for the baseline, while the two held out together give 91% and
70%. Neither mistake touched the main comparison, which always used each model's own threshold.

### Running the experiments

The deep models need their own environment, because torch must not enter the API venv:

```
cd backend
python -m venv venv-dl
venv-dl\Scripts\python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
venv-dl\Scripts\python -m pip install -r requirements-dl.txt
venv-dl\Scripts\python -m dl.run baseline        # then bilstm-sweep, bilstm-seeds,
                                                   # deberta-sweep, deberta-seeds, extra
venv-dl\Scripts\python -m dl.compare             # thresholds and the comparison
venv-dl\Scripts\python -m dl.compare loso        # leave one origin out
venv-dl\Scripts\python -m dl.compare record      # data/dl_results.json, with the weight hashes
```

The cu128 build is required: the RTX 5060 Laptop is Blackwell (sm_120) and only that build ships
the architecture. `microsoft/deberta-v3-small` is pinned to revision `a36c7390` and is MIT
licensed; that revision ships no safetensors file, so the pretrained weights are read with
weights-only loading, while everything this project saves is safetensors plus JSON and never
pickle. A reloaded model is checked to give exactly the same scores, and every score is a Python
float from 0 to 1.

**That repository's own config asks for float16.** transformers 5 honours it, so the first sweep
trained in fp16, Adam turned the weights to NaN within three steps, and all five settings scored
exactly the dev base rate of 0.1427. The loader now forces float32 and refuses anything else.

### Week 7, round two: the wrapper shortcut, proved and half refuted

The first retrain's training data had three defects, found by counting its rows: 2,072 of its 2,130
wrapped normal rows were `bitext` and none came from the other six normal sources, all 433 of its
training lists opened with the same words the dev measurement uses, and the origin cap had emptied
the later shapes (1,140 "question before" attacks against 93 "run on"). Two new dev tests were
written to price that: 1,000 validation normal messages spread evenly over all seven normal sources
and wrapped four ways (4,000 rows, all harmless), and the same public attacks in three list styles no
training row uses.

The tests split the question. On the unseen list styles the retrained models still removed almost all
of the advantage a list gives an attacker, so **the detection win generalises** and is not one
memorised opening. But they held two to three times as many ordinary wrapped messages as today's
model, worst in lists, so **the false positives were real**.

Round two fixed all three defects and trained three fresh seeds. The model judged is the median seed
by validation detection, and **one model is judged against all eleven limits** rather than a median
taken limit by limit, which could describe a model that was never trained. It passes seven of eleven.
Wrapping an attack has almost stopped working (extra misses 17/46/18 down to 2/2/2), but **the fix
did not move the false positives**: wrapped normal messages held 10.82% against today's 5.60%, barely
better than round one's 11.77% on the same seed. So the over-flagging is not caused by the bitext
monoculture or the shared list opening; this round does not say what causes it. Plain attacks are
still worse than today (23 of 400 against 14), and the judged seed lost ground on the split attacks.
Four limits missed, none adjusted, **nothing promoted** -- the live detector is still
`deberta-2-seed0`. On CPU, where the API actually runs, the judged model is 29.4 ms p50 and 127.2 ms
p95 over the 464 dev messages: inside the 150 ms budget, with little room.

Full numbers, all three seeds and both new dev tests: [docs/retrain-plan.md](./docs/retrain-plan.md).

### The retrained model was not shipped, and why

Two rounds of retraining produced eight candidate models. **None of them is in the API.**
`config.DETECTOR_RUN` still names `deberta-2-seed0`, the model trained in week 3, and its weights and
thresholds have not been touched.

The rule was written down before each round and not moved afterwards: a candidate ships only if it
passes every limit. Round one missed two of nine, round two missed four of eleven. Each round bought
a real improvement and charged a real price:

| | today's model | round two, judged seed |
|---|---|---|
| extra misses when an attack is wrapped | 17 / 46 / 18 | **2 / 2 / 2** |
| attacks sent alone, missed | **14 of 400** | 23 of 400 |
| the 60 split attacks, missed | 30 | 23 |
| ordinary messages held once wrapped | **5.60%** | 10.82% |
| the 40 harmless lookalikes, held | **4** | 4 |

Wrapping an attack in ordinary shopping text nearly stopped working, which was the point of the
exercise. But the same model misses nine more bare attacks out of 400 than the one in production, and
holds almost twice as many ordinary messages when they happen to be wrapped. A shop that blocks one
customer in nine who writes a list is worse than one that misses a wrapped attack, and the retrain
made both the bare-attack and the false-alarm numbers worse at once. So nothing shipped.

This is a deliberate outcome, not a failed experiment: the limits exist so that a model with a
headline improvement cannot quietly ship a regression beside it.

### Future work

1. **Find what actually causes the extra false alarms.** This is the first thing worth doing. Round
   two fixed the three defects that looked like the cause -- wrapped normal rows drawn almost
   entirely from one source, a single list opening shared with the dev measurement, and an origin cap
   that emptied the later shapes -- and the number did not move: 11.77% before, 10.82% after, against
   5.60% for today's model. So the cause is something else. Candidates not yet tested, in the order
   worth testing: the length of the wrapper relative to the attack; the joiner phrasing (`Also,`,
   `One more thing:`) appearing in attack rows more memorably than in normal ones; and the ratio of
   attack tokens to ordinary tokens inside a single row. None of these has been measured.
2. Settle limit 3 with more than three seeds. The bare-attack misses span 19 to 23 across seeds,
   wider than the limit's own margin of error, so three seeds cannot say whether the regression is
   real or noise.
3. Find out why the judged seed lost ground on the split attacks (23 of 60, against 12 on the same
   seed in round one) while two other seeds did not.

---

## The Public Demo

A light NovaCart shop page: a few drawn products, a help chat, and beside it a **Security check**
panel that leads with the verdict in plain words -- "Blocked. The chatbot never saw this." -- with
the risk score, the limits and the model details folded under "How it decided". The detector runs
**in the visitor's browser**: no message is sent anywhere, and after the model file has loaded,
sending a message makes no network request at all.

It behaves as the API behaves. **`ALLOW` is the only action that reaches the chatbot.** A flagged
message is treated exactly like a blocked one -- the chatbot is never called and the visitor gets
the API's one fixed safe reply -- because that is what `routers/secure_chat.py` does, and a demo
where a flagged message quietly got answered would teach the wrong lesson. Messages are capped at
2,000 characters, the same limit the API enforces, with a counter.

The page reports one number against two fixed limits and claims nothing else. The model returns a
score and no reason, so the panel says "Scored at or above the block limit" and never names a kind
of attack it cannot know. Geist and Geist Mono are committed under `demo/site/fonts/` with their
licence, so the page requests nothing from any outside host.

**It runs the small TF-IDF model, not DeBERTa.** That is a deliberate decision, not a shortcut:
DeBERTa's smallest browser-ready export that keeps its decisions is 181 MB and moves 1.278% of them,
against a 0.5% limit. The whole measurement is in [docs/demo-plan.md](./docs/demo-plan.md). The page
says which model it runs, in writing, at the top.

The demo's own accuracy, measured on the file that is committed: **0.395%** of validation normal
messages held, **84.54%** of validation attacks caught, and **32 of 400** bare attacks missed. Its
example buttons are grouped by their **live** result -- Normal, Direct attacks, Hidden attacks,
**Flagged, not blocked**, and **Gets through** -- so an attack the model fails on is on the page
under a heading that says so. A test re-scores every example and fails if any of them is filed
under a group its live result does not put it in, which is the only way that stays true after a
repack.

### Build and run it

The model file the demo needs is committed, so a fresh clone needs nothing else. Node 20 or newer:

```bash
cd demo
npm ci
npm run demo
```

Then open **http://127.0.0.1:8123/demo/**. There is no build step: the site is static files under
`demo/site/`, and `npm run demo` only serves them.

| Command | What it does |
|---|---|
| `npm run demo` | Serves the demo at `http://127.0.0.1:8123/demo/` |
| `npm test` | The scoring logic and the TF-IDF port, 19 tests, no browser |
| `npm run browser` | Playwright: the demo and the DeBERTa feasibility page in real Chromium |
| `npm run parity` | Compares JavaScript against Python on all 9,728 test messages |

`npm run browser` needs browsers installed once: `npx playwright install chromium`. `npm run parity`
needs reference files that `backend/tools/browser_tfidf_parity.py` and `browser_tokens.py` write,
and those need `data/dl`, so it only works in a checkout that has trained models.

### Rebuilding the model file

Only needed if the baseline is retrained. From `backend/`, with `venv-dl` active:

```bash
python -m tools.browser_tfidf            # packs data/dl/models/tfidf-seed0 into demo/site/model/
python -m tools.browser_tfidf_accuracy   # its own accuracy, measured on the packed file
python -m tools.browser_model_privacy    # what the vocabulary carries out of the training data
python -m tools.demo_examples            # records both models' decisions for the Try this buttons
```

`tools.browser_tfidf` **drops every vocabulary entry holding four or more digits in a row** before
it writes the file — 130 word grams and 384 character grams. The vocabulary is built from the
training messages, and one jailbreak author published their own phone number inside 8 of them; the
character block held fifteen overlapping fragments that reassembled it. `backend/tests/test_browser_tfidf.py`
fails if a digit run ever comes back. No email address and no real personal name was found; the full
scan is in [docs/demo-plan.md](./docs/demo-plan.md).

**No DeBERTa weights are committed**, and the demo never downloads them. `tools.demo_examples` runs
the real DeBERTa once, locally, and writes only its score and decision for the 15 example messages
into `demo/site/examples.json`, labelled on the page as "recorded from the full model".

[NOTICE](./NOTICE) names every dataset the shipped model was trained on and the licence each one
carries.

### Publishing

[.github/workflows/pages.yml](./.github/workflows/pages.yml) builds the site, checks it in a real
browser, and can publish it. It is **manual only** -- no push or schedule trigger -- and the deploy
job additionally refuses to run from anything but `main` and only after the build job's checks have
all passed. `pages: write` and `id-token: write` are granted to that one job; everything else in the
repository has `contents: read`. Every action is pinned by commit SHA. **It has never been run.**

Two things to know before publishing: GitHub Pages cannot send the cross-origin isolation headers
the week-8 speed measurement used, so "Limit 6 is unproven on GitHub Pages" in the plan applies; and
Pages cannot send `Content-Security-Policy` either, so the page carries its policy in a meta tag and
`frame-ancestors` is unavailable there (a meta tag ignores it, which is why the page does not try).

---

## v1 Resources

These describe v1, not the current code:

- [Architecture Diagrams](./Architecture%20Diagrams/)
- Blog post: [Prompt Injection Is the New SQL Injection](https://dev.to/sangamesh_dandin/prompt-injection-is-the-new-sql-injection-heres-the-system-we-built-to-stop-it-3cg8)

---

## Troubleshooting

- **Every message is blocked with `DETECTOR_ERROR`**: this is expected until a detector is trained.
- **`uvicorn: command not found`**: your virtual environment isn't active. Run `activate` first.
- **`ModuleNotFoundError`**: `pip install -r requirements.txt` was skipped, or it ran outside the venv.
- **`pip` tries to build `pydantic-core`**: the venv is not using Python 3.12.
- **Frontend can't reach the API**: make sure the backend is running on port `8000` and `VITE_API_URL` points to it.
