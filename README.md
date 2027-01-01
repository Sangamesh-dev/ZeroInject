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

**These are validation results for a simple baseline, not a measure of real protection.** Set A leaves out PromptShield, set B includes it. REVIEW and BLOCK both count as flagged.

| Validation | Set A | Set B |
|---|---|---|
| Attacks flagged | 78.2% | 98.1% |
| Normal messages flagged, all | 0.99% | 0.99% |
| Normal messages flagged, shop questions | 0.02% | 0.30% |
| Normal messages flagged, outside shop | 2.9% | 2.3% |

Known weaknesses:

- PromptShield's joined-task attacks use a few fixed sentences. Without those sentences, set B finds 1.4% of them instead of 99.4%.
- Trained without neuralchemy, the model finds 66% of neuralchemy's attacks. Trained without PromptShield, it flags 25% of PromptShield's normal messages.
- The BLOCK threshold aims for 0.1% false positives. There is too little data to prove that.
- No copies were found between the splits by our checks. That does not prove there are none.

### Data Licences

| Source | Use | Licence |
|---|---|---|
| [PromptShield](https://huggingface.co/datasets/hendzh/PromptShield) | Set B only | Apache-2.0 card, includes Alpaca (CC BY-NC 4.0) |
| [jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | Training | Apache-2.0 |
| [Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) | Training | Apache-2.0 |
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | Normal shop questions | CDLA-Sharing-1.0 |
| [Qualifire prompt injections benchmark](https://huggingface.co/datasets/rogue-security/prompt-injections-benchmark) | Final test only | CC BY-NC 4.0 |
| [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | Harmful request report | MIT |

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
