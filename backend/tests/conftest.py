"""Shared test helpers. Fake detectors live here and nowhere else."""
import os
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["DATABASE_URL"] = "sqlite://"  # never open the developer's real database

from db import database  # noqa: E402
from main import app  # noqa: E402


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

    def make(detector=None):
        if detector is not None:
            from pipeline.detector import get_detector

            app.dependency_overrides[get_detector] = lambda: detector
        client = TestClient(app, base_url="http://localhost:8000")  # the app refuses "testserver"
        client.__enter__()  # runs startup, which creates and migrates the tables
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)
    app.dependency_overrides.clear()
    engine.dispose()
