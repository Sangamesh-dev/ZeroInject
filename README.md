# ZeroInject Shield

Prompt injection defense middleware for LLM-powered applications.

> **v2 is in progress, and no detector is connected yet.** Until there is one, the shield blocks every message on purpose.
> v2 replaces the hosted models of v1 with a detector trained and run locally. The last v1 code is at the git tag `v1-groq`.

ZeroInject Shield sits between user input and your AI backend. It scores every message and decides whether the message may reach the model. If it cannot get a valid score, it blocks.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Request Flow](#request-flow)
- [Security Design](#security-design)
- [Setup](#setup)
- [Running the System](#running-the-system)
- [Tests](#tests)
- [Data and Baseline Model](#data-and-baseline-model)
- [Deep Learning Detectors](#deep-learning-detectors)
- [v1 Resources](#v1-resources)
- [Troubleshooting](#troubleshooting)

---

## Project Structure

```
├── backend/               # FastAPI middleware: detector interface, policy, logging
│   ├── pipeline/          # detector.py, policy.py, chatbot.py
│   ├── ml/                # Data splits and the baseline model. Not connected to the API
│   ├── eval/              # Offline evaluation with locked final sets
│   └── tests/             # Offline tests, one or more for every known bypass
├── frontend/              # Analytics dashboard (Vite + React)
├── frontend-business/     # NovaCart e-commerce sandbox (Vite + React)
├── data/                  # Manifest, dropped ids and shop questions. Downloads and splits stay local
├── datasets/              # JailbreakBench files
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

1. **Validate**: the request must be `{"input": "<text>"}` with 1 to 10,000 characters. Anything else is a 422.
2. **Detect**: a detector returns a status and a score from 0 to 1.
3. **Decide**: the policy turns the result into one action and a reason code.
4. **Enforce**: only `ALLOW` reaches the chatbot, with exactly the text that was scored. `REVIEW` and `BLOCK` return a fixed safe reply.
5. **Log**: the message, score, action, detector and reason code go to the local database.

| Detector result | Action | Logged verdict | Reason code |
|---|---|---|---|
| Error, exception or invalid score | `BLOCK` | `BLOCKED` | `DETECTOR_ERROR` |
| Score 0.7 or higher | `BLOCK` | `BLOCKED` | `SCORE_BLOCK` |
| Score 0.4 up to 0.7 | `REVIEW` | `FLAGGED` | `SCORE_REVIEW` |
| Score below 0.4 | `ALLOW` | `SAFE` | `SCORE_BELOW_REVIEW` |

The thresholds are provisional. They come from v1 and have not been measured against any trained detector.

## Security Design

- **Fail closed**: a missing, broken or out-of-range score always blocks.
- **No keyword rules**: the policy never sees the message, so no word in it can change the outcome.
- **One path**: `/api/analyze` and `/api/secure-chat` share the same detector and policy.
- **Strictest wins**: when company rules are added, they can only make a decision stricter.
- **Local only**: there is no login yet, so the servers listen on 127.0.0.1. Do not expose them to a network.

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

### 2. Frontends

```bash
cd frontend
npm ci
```

Repeat in `frontend-business/` for the e-commerce sandbox. Both frontends read the backend address from `VITE_API_URL` and use `http://localhost:8000` if it is not set.

### 3. Chatbot (optional)

```bash
ollama pull llama3.2
```

Set `OLLAMA_URL`, `OLLAMA_MODEL` and `OLLAMA_TIMEOUT_SECONDS` in `backend/.env` to change the defaults. If Ollama is not running, allowed messages get a fixed fallback reply.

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

**Terminal 2: dashboard**
```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5174
```

**Terminal 3: e-commerce sandbox (optional)**
```bash
cd frontend-business
npm run dev -- --host 127.0.0.1 --port 5173
```

A v1 database keeps working. The backend adds the new columns on startup and leaves the old rows as they are.

---

## Tests

```bash
cd backend
venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest
```

The tests use no network. Every known bypass is listed in [docs/bypasses.md](./docs/bypasses.md) with the test that covers it.

---

## Data and Baseline Model

This part is offline. It is not connected to the API, which still blocks everything until a detector is added.

```bash
cd backend
pip install -r requirements-ml.txt
python -m ml.build     # rebuild the splits. Writes data/manifest.json and data/dropped_ids.csv
python -m eval.run     # train and evaluate on validation. Writes data/results.json
```

[docs/label-policy.md](./docs/label-policy.md) defines what counts as an attack. The final test sets are locked. They open only with `--final`, and every use is written to `data/final_uses.log`. They have not been opened yet.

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
- The label review above was done by an AI assistant, not a person. The error rate of those labels is unknown until `data/label_check_v2.csv` is filled in.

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
| CPU latency, 10,000 characters | 9.3 ms | 22.0 ms | **1,104 ms** |
| Model on disk | 3.8 MiB | 33.7 MiB | 541.3 MiB |
| Peak GPU memory to train | none (CPU) | 748 MiB | 5,036 MiB |
| Time to train | 6 s | 47 s | 205 s |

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
- **DeBERTa costs about 1.1 seconds of CPU per 10,000-character message**, 110 times the baseline,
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
