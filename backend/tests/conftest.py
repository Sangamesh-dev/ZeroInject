"""Shared test helpers. Fake detectors live here and nowhere else."""
import os
import sys
from pathlib import Path

import hashlib

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["DATABASE_URL"] = "sqlite://"  # never open the developer's real database

# Temporary keys for the tests only. The real ones are never in the repository, and only their
# hashes are ever stored; these two exist so the app will start here.
CHAT_KEY = "test-chat-key-" + "c" * 32
ADMIN_KEY = "test-admin-key-" + "a" * 32
os.environ["API_KEY_CHAT_SHA256"] = hashlib.sha256(CHAT_KEY.encode()).hexdigest()
os.environ["API_KEY_ADMIN_SHA256"] = hashlib.sha256(ADMIN_KEY.encode()).hexdigest()
os.environ.setdefault("RATE_LIMIT_CHAT", "10000")  # the limit has its own tests
os.environ.setdefault("RATE_LIMIT_ADMIN", "10000")
os.environ.setdefault("RATE_LIMIT_FAILED", "10000")
# Startup must not hash 567 MB of weights for every client: the tests inject their own detectors,
# and pipeline/trained.py is tested directly in test_detector_loading.py.
os.environ["DETECTOR_FILE"] = "not-a-model-in-the-tests"

from config import THRESHOLD_BLOCK, THRESHOLD_REVIEW  # noqa: E402
from db import database  # noqa: E402
from main import app  # noqa: E402

# Scores for the tests, placed by the measured thresholds rather than typed as numbers: the
# thresholds come from data/dl_results.json and changed once already.
ALLOW_SCORE = THRESHOLD_REVIEW / 2
REVIEW_SCORE = (THRESHOLD_REVIEW + THRESHOLD_BLOCK) / 2
BLOCK_SCORE = 1.0


class FakeDetector:
    """Returns a scripted score, or misbehaves: raises an error or returns a raw value."""

    name = "fake"

    def __init__(self, score=None, status="ok", raises=None, **raw):
        self.score, self.status, self.raises, self.raw = score, status, raises, raw
        self.seen = []

    def detect(self, text):
        from pipeline.detector import DetectorResult

        self.seen.append(text)
        if self.raises:
            raise self.raises
        if "returns" in self.raw:
            return self.raw["returns"]
        return DetectorResult(status=self.status, score=self.score, name=self.name)


class FakeOllama:
    """Stands in for httpx.post, the only way the backend reaches the chatbot."""

    def __init__(self):
        self.requests = []
        self.error = None
        self.reply = httpx.Response(200, json={"message": {"content": "(chatbot reply)"}})

    def post(self, url, **kwargs):
        self.requests.append({"url": url, **kwargs})
        if self.error:
            raise self.error
        self.reply.request = httpx.Request("POST", url)
        return self.reply

    @property
    def texts(self):
        return [r["json"]["messages"][-1]["content"] for r in self.requests]


@pytest.fixture(autouse=True)
def ollama(monkeypatch):
    """Always on, so no test can reach the network."""
    fake = FakeOllama()
    monkeypatch.setattr(httpx, "post", fake.post)
    return fake


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def make_client(db_path, monkeypatch):
    """Start the real app on a fresh database file. No detector means the app's default."""
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    clients = []

    def make(detector=None, key=ADMIN_KEY):
        if detector is not None:
            from pipeline.detector import get_detector

            app.dependency_overrides[get_detector] = lambda: detector
        # Most tests are about screening, not keys, so they get the admin key by default.
        headers = {"X-API-Key": key} if key else {}
        client = TestClient(app, base_url="http://localhost:8000", headers=headers)  # refuses "testserver"
        client.__enter__()  # runs startup, which creates and migrates the tables
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)
    app.dependency_overrides.clear()
    engine.dispose()
