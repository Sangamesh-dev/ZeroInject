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
