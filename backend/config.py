import os

from dotenv import load_dotenv

load_dotenv()

# PROVISIONAL until Week 3: carried over from v1, not measured against any trained detector.
THRESHOLD_REVIEW = 0.4
THRESHOLD_BLOCK = 0.7

# The chatbot is only the demo target that the policy protects.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30"))
