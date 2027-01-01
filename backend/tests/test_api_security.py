"""
Locking the API down: keys, roles, rate limits, body and input size, content type, CORS.

Gate statement for the register: these are new holes closed this week, not v1 behaviour.
"""
import hashlib
import math
import threading
import time

import pytest

from conftest import ADMIN_KEY, CHAT_KEY, FakeDetector

CHAT_PATHS = ("/api/analyze", "/api/secure-chat")
ADMIN_PATHS = ("/api/logs", "/api/stats")


def ask(client, path, text="where is my parcel?", **kwargs):
    if path in CHAT_PATHS:
        return client.post(path, json={"input": text}, **kwargs)
    return client.get(path, **kwargs)


# --- keys open the right doors ---

@pytest.mark.parametrize("path", CHAT_PATHS + ADMIN_PATHS)
def test_without_a_key_nothing_but_health_answers(make_client, path):
    client = make_client(FakeDetector(score=0.1), key=None)
    assert ask(client, path).status_code == 401


@pytest.mark.parametrize("path", CHAT_PATHS + ADMIN_PATHS)
def test_a_wrong_key_is_refused(make_client, path):
    client = make_client(FakeDetector(score=0.1), key="not-the-key")
    assert ask(client, path).status_code == 401


@pytest.mark.parametrize("path", CHAT_PATHS)
def test_the_chat_key_opens_the_two_screening_endpoints(make_client, path):
    client = make_client(FakeDetector(score=0.1), key=CHAT_KEY)
    assert ask(client, path).status_code == 200


@pytest.mark.parametrize("path", ADMIN_PATHS)
def test_the_chat_key_does_not_open_the_admin_endpoints(make_client, path):
    client = make_client(FakeDetector(score=0.1), key=CHAT_KEY)
    assert ask(client, path).status_code == 403


@pytest.mark.parametrize("path", CHAT_PATHS + ADMIN_PATHS)
def test_the_admin_key_opens_everything(make_client, path):
    client = make_client(FakeDetector(score=0.1), key=ADMIN_KEY)
    assert ask(client, path).status_code == 200


def test_health_needs_no_key_and_says_only_ok(make_client):
    client = make_client(FakeDetector(score=0.1), key=None)
    answer = client.get("/api/health")
    assert answer.status_code == 200
    assert answer.json() == {"status": "ok"}, "health must not name the detector or anything else"


def test_a_refusal_does_not_say_which_key_was_expected(make_client):
    client = make_client(FakeDetector(score=0.1), key="not-the-key")
    detail = client.get("/api/logs").json()["detail"]
    assert "key" in detail.lower()
    for leak in (ADMIN_KEY, CHAT_KEY, hashlib.sha256(ADMIN_KEY.encode()).hexdigest()[:8]):
        assert leak not in detail


def test_the_server_refuses_to_start_without_both_keys(make_client, monkeypatch):
    import security

    monkeypatch.setattr(security, "KEY_HASHES", {"chat": "", "admin": security.KEY_HASHES["admin"]})
    with pytest.raises(RuntimeError, match="API_KEY"):
        make_client(FakeDetector(score=0.1))


def test_only_hashes_are_held_in_memory():
    import security

    assert set(security.KEY_HASHES) == {"chat", "admin"}
    assert all(len(h) == 64 and h == h.lower() for h in security.KEY_HASHES.values())


# --- how much may be sent ---

def test_a_message_over_two_thousand_characters_is_refused(make_client):
    client = make_client(FakeDetector(score=0.1))
    assert client.post("/api/analyze", json={"input": "a" * 2001}).status_code == 422
    assert client.post("/api/analyze", json={"input": "a" * 2000}).status_code == 200


def test_a_body_over_thirty_two_kilobytes_is_refused_with_413(make_client):
    client = make_client(FakeDetector(score=0.1))
    answer = client.post("/api/analyze", content=b'{"input": "' + b"a" * 33_000 + b'"}',
                         headers={"Content-Type": "application/json"})
    assert answer.status_code == 413


def test_a_body_under_the_cap_still_works(make_client):
    client = make_client(FakeDetector(score=0.1))
    assert client.post("/api/analyze", json={"input": "a" * 1_000}).status_code == 200


def test_a_missing_or_wrong_content_type_is_refused_with_415(make_client):
    client = make_client(FakeDetector(score=0.1))
    body = b'{"input": "hello"}'
    assert client.post("/api/analyze", content=body, headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post("/api/analyze", content=body, headers={"Content-Type": ""}).status_code == 415


def test_a_json_content_type_with_a_charset_is_accepted(make_client):
    client = make_client(FakeDetector(score=0.1))
    answer = client.post("/api/analyze", content=b'{"input": "hello"}',
                         headers={"Content-Type": "application/json; charset=utf-8"})
    assert answer.status_code == 200


# --- rate limits ---

def test_the_chat_key_is_limited_per_minute(make_client, monkeypatch):
    import security

    monkeypatch.setattr(security, "LIMITS", {**security.LIMITS, "chat": 3})
    security.seen.clear()
    client = make_client(FakeDetector(score=0.1), key=CHAT_KEY)
    codes = [client.post("/api/analyze", json={"input": "hello"}).status_code for _ in range(5)]
    assert codes.count(200) == 3 and codes.count(429) == 2


def test_the_admin_key_has_its_own_larger_limit(make_client, monkeypatch):
    import security

    monkeypatch.setattr(security, "LIMITS", {**security.LIMITS, "chat": 1, "admin": 4})
    security.seen.clear()
    client = make_client(FakeDetector(score=0.1), key=ADMIN_KEY)
    codes = [client.get("/api/stats").status_code for _ in range(6)]
    assert codes.count(200) == 4 and codes.count(429) == 2


def test_a_rate_limited_answer_says_when_to_come_back(make_client, monkeypatch):
    import security

    monkeypatch.setattr(security, "LIMITS", {**security.LIMITS, "chat": 1})
    security.seen.clear()
    client = make_client(FakeDetector(score=0.1), key=CHAT_KEY)
    client.post("/api/analyze", json={"input": "hello"})
    answer = client.post("/api/analyze", json={"input": "hello"})
    assert answer.status_code == 429
    assert 1 <= int(answer.headers["Retry-After"]) <= 60


def test_wrong_keys_from_one_address_are_limited_too(make_client, monkeypatch):
    import security

    monkeypatch.setattr(security, "LIMITS", {**security.LIMITS, "failed": 3})
    security.seen.clear()
    client = make_client(FakeDetector(score=0.1), key="not-the-key")
    codes = [client.get("/api/stats").status_code for _ in range(5)]
    assert codes.count(401) == 3 and codes.count(429) == 2


# --- what the week 4 review found: a refusal counted, and Retry-After lied ---

def test_a_refused_request_does_not_count_towards_the_limit(monkeypatch):
    import security

    security.seen.clear()
    assert security.over_limit("bucket", 2) is None
    assert security.over_limit("bucket", 2) is None
    first = security.over_limit("bucket", 2)
    assert first is not None
    for _ in range(40):
        again = security.over_limit("bucket", 2)
    assert again is not None
    assert again <= first, "40 refusals must not push the wait further out"
    assert len(security.seen["bucket"]) == 2, "only the two calls that were served are counted"


def test_retry_after_is_long_enough_and_no_longer(monkeypatch):
    import security

    monkeypatch.setattr(security, "WINDOW_SECONDS", 2)
    security.seen.clear()
    assert security.over_limit("bucket", 1) is None
    wait = security.over_limit("bucket", 1)
    assert 1 <= wait <= 2
    time.sleep(wait)
    assert security.over_limit("bucket", 1) is None, "the wait it asked for was not enough"


def test_after_waiting_retry_after_the_next_request_works(make_client, monkeypatch):
    import security

    monkeypatch.setattr(security, "WINDOW_SECONDS", 2)
    monkeypatch.setattr(security, "LIMITS", {**security.LIMITS, "chat": 2})
    security.seen.clear()
    client = make_client(FakeDetector(score=0.1), key=CHAT_KEY)
    ask = lambda: client.post("/api/analyze", json={"input": "hello"})

    assert [ask().status_code for _ in range(2)] == [200, 200]
    refused = [ask() for _ in range(40)]
    assert {r.status_code for r in refused} == {429}
    wait = int(refused[-1].headers["Retry-After"])
    assert 1 <= wait <= 2
    time.sleep(wait)
    assert ask().status_code == 200, "the 40 refusals kept pushing the window"


def test_counting_is_safe_when_many_requests_arrive_at_once():
    import security

    security.seen.clear()
    allowed = []
    start = threading.Barrier(20)

    def call():
        start.wait()
        for _ in range(10):
            if security.over_limit("rush", 50) is None:
                allowed.append(1)

    threads = [threading.Thread(target=call) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert sum(allowed) == 50, f"200 calls against a limit of 50 let {sum(allowed)} through"
    assert len(security.seen["rush"]) == 50


def test_addresses_are_forgotten_once_their_window_has_passed(monkeypatch):
    import security

    monkeypatch.setattr(security, "WINDOW_SECONDS", 1)
    security.seen.clear()
    for number in range(500):
        security.over_limit(f"failed:10.0.0.{number}", 10)
    assert len(security.seen) == 500
    time.sleep(1.1)
    security.over_limit("failed:10.0.0.1", 10)
    assert len(security.seen) < 10, f"{len(security.seen)} buckets are still held"


def test_the_window_is_configurable():
    import os

    import security

    assert security.WINDOW_SECONDS == int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))


def test_the_limits_are_configurable():
    import security

    assert set(security.LIMITS) == {"chat", "admin", "failed"}
    assert security.LIMITS["chat"] == int(__import__("os").environ["RATE_LIMIT_CHAT"])


# --- CORS ---

def test_only_the_two_frontends_are_allowed(make_client):
    import main

    assert sorted(main.ALLOWED_ORIGINS) == ["http://localhost:5173", "http://localhost:5174"]


def test_another_origin_gets_no_cors_header(make_client):
    client = make_client(FakeDetector(score=0.1))
    answer = client.post("/api/analyze", json={"input": "hello"},
                         headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in {k.lower() for k in answer.headers}
