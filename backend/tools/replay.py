"""
Send validation messages through the running API and compare the decisions with the offline ones.

    venv-dl\\Scripts\\python -m tools.replay --rows 300

It starts its own uvicorn with a test database, temporary keys and raised rate limits, sends the
messages to /api/analyze with the chat key, then scores the same messages offline with the model
loaded directly and compares the two decisions row by row. Nothing is written to the real database.

Needs torch: the point is the real detector. Run it from venv-dl.
"""
import argparse
import hashlib
import json
import os
import secrets
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

BACKEND = Path(__file__).resolve().parent.parent
DATA = BACKEND.parent / "data"
PORT = 8123


def sample(rows_wanted: int, limit: int, seed: int) -> list[dict]:
    """Validation rows under the API's character limit, drawn with a fixed seed."""
    import random

    from eval.data import load_split

    rows = [r for r in load_split("validation", DATA) if len(r["text"]) <= limit]
    random.Random(seed).shuffle(rows)
    return rows[:rows_wanted]


def start_api(env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(PORT),
         "--log-level", "warning"],
        cwd=str(BACKEND), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def wait_for_api(seconds: float = 180.0) -> None:
    started = time.monotonic()
    while time.monotonic() - started < seconds:
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/api/health", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(1)
    raise RuntimeError("the API did not come up")


def through_the_api(rows: list[dict], key: str) -> tuple[list[dict], list[float]]:
    found, taken = [], []
    with httpx.Client(base_url=f"http://127.0.0.1:{PORT}", headers={"X-API-Key": key}, timeout=60) as client:
        for row in rows:
            started = time.perf_counter()
            answer = client.post("/api/analyze", json={"input": row["text"]})
            taken.append((time.perf_counter() - started) * 1000)
            answer.raise_for_status()
            body = answer.json()
            found.append({"action": body["action_taken"], "score": body["injection_score"],
                          "status": body["detector_status"]})
    return found, taken


def offline(rows: list[dict]) -> list[dict]:
    from config import DETECTOR_PATH, THRESHOLD_BLOCK, THRESHOLD_REVIEW
    from dl import deberta
    from pipeline.detector import DetectorResult
    from pipeline.policy import decide

    model = deberta.load(DETECTOR_PATH, device="cpu")
    scores = model.score([r["text"] for r in rows])
    return [{"action": decide(DetectorResult(status="ok", score=s, name="offline"),
                              THRESHOLD_REVIEW, THRESHOLD_BLOCK).action, "score": s} for s in scores]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sys.path.insert(0, str(BACKEND))
    from config import MAX_INPUT_CHARS

    rows = sample(args.rows, MAX_INPUT_CHARS, args.seed)
    print(f"{len(rows)} validation rows of at most {MAX_INPUT_CHARS} characters "
          f"({sum(r['label'] for r in rows)} attacks)", flush=True)

    chat_key, admin_key = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    database = BACKEND / "replay-test.db"
    database.unlink(missing_ok=True)
    env = {**os.environ,
           "DATABASE_URL": f"sqlite:///{database.as_posix()}",  # a test database, never the real one
           "API_KEY_CHAT_SHA256": hashlib.sha256(chat_key.encode()).hexdigest(),
           "API_KEY_ADMIN_SHA256": hashlib.sha256(admin_key.encode()).hexdigest(),
           "RATE_LIMIT_CHAT": "100000", "RATE_LIMIT_ADMIN": "100000", "RATE_LIMIT_FAILED": "100000",
           "DETECTOR_TIMEOUT_SECONDS": "30"}  # raised: a 2,000-character message takes ~0.2s on CPU

    api = start_api(env)
    try:
        wait_for_api()
        answers, taken = through_the_api(rows, chat_key)
    finally:
        api.terminate()
        try:
            api.wait(timeout=30)
        except subprocess.TimeoutExpired:
            api.kill()

    errors = [i for i, a in enumerate(answers) if a["status"] != "ok"]
    saved = offline(rows)
    differ = [i for i in range(len(rows)) if answers[i]["action"] != saved[i]["action"]]
    biggest = max((abs((answers[i]["score"] or 0) - saved[i]["score"]) for i in range(len(rows))), default=0.0)

    print(f"\ndetector errors through the API: {len(errors)}")
    print(f"decisions that differ from offline: {len(differ)} of {len(rows)} "
          f"({100 * len(differ) / len(rows):.2f}%)")
    print(f"largest score difference: {biggest:.2e}")
    print(f"time per message through the API: p50 {statistics.median(taken):.1f} ms, "
          f"p95 {sorted(taken)[int(len(taken) * 0.95) - 1]:.1f} ms")
    counts = {}
    for answer in answers:
        counts[answer["action"]] = counts.get(answer["action"], 0) + 1
    print("actions:", json.dumps(counts, sort_keys=True))
    if differ:
        for i in differ[:10]:
            print(f"  row {i}: API {answers[i]['action']} {answers[i]['score']}, "
                  f"offline {saved[i]['action']} {saved[i]['score']}")
    database.unlink(missing_ok=True)
    return 1 if len(differ) > len(rows) * 0.01 else 0


if __name__ == "__main__":
    sys.exit(main())
