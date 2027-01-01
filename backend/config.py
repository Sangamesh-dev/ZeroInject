import os
from pathlib import Path

from dotenv import load_dotenv

from pipeline.trained import read_thresholds

load_dotenv()

# The trained detector and its thresholds. The thresholds are read from the file the week 3
# comparison wrote; they are never retyped here, so the API and the report cannot drift apart.
# Two names, because dl/run.py saved the weights under the kind and seed while the comparison
# records them under the run: "deberta-2-seed0" is the identity in data/dl_results.json (its
# thresholds and its hash), "deberta-seed0" is the file on disk.
DETECTOR_RUN = os.getenv("DETECTOR_RUN", "deberta-2-seed0")
DETECTOR_FILE = os.getenv("DETECTOR_FILE", "deberta-seed0")
DATA = Path(__file__).resolve().parent.parent / "data"
DETECTOR_PATH = DATA / "dl" / "models" / DETECTOR_FILE
DETECTOR_RESULTS = DATA / "dl_results.json"
DETECTOR_AT_ONCE = int(os.getenv("DETECTOR_AT_ONCE", "2"))
DETECTOR_TIMEOUT_SECONDS = float(os.getenv("DETECTOR_TIMEOUT_SECONDS", "5"))

_thresholds = read_thresholds(DETECTOR_RESULTS, DETECTOR_RUN)
# None means no measured thresholds: the detector is unavailable too, so everything is blocked.
THRESHOLD_REVIEW = _thresholds["review"] if _thresholds else None
THRESHOLD_BLOCK = _thresholds["block"] if _thresholds else None

MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "2000"))

# The sentence cleaner, off unless this is true. With it false every decision, log row and response
# body is exactly what it was before the cleaner existed.
SANITIZE_ENABLED = os.getenv("SANITIZE_ENABLED", "false").strip().lower() == "true"
# Caps for one attempt: more sentences than this, or longer than this, means BLOCK and no clean.
SANITIZE_MAX_SENTENCES = int(os.getenv("SANITIZE_MAX_SENTENCES", "8"))
SANITIZE_TIMEOUT_SECONDS = float(os.getenv("SANITIZE_TIMEOUT_SECONDS", "3.0"))
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "30"))

# The chatbot is only the demo target that the policy protects.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30"))
