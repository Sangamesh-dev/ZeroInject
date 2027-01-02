"""Old v1 rows must stay readable, and the history must not change."""
import json
import sqlite3

import pytest

from conftest import ALLOW_SCORE, BLOCK_SCORE, FakeDetector, REVIEW_SCORE

# The exact v1 table, copied from the last v1 commit. Do not update it with the model.
V1_TABLE = """
CREATE TABLE analysis_logs (
    id INTEGER NOT NULL PRIMARY KEY, timestamp VARCHAR, original_input TEXT, sanitized_input TEXT,
    verdict VARCHAR, injection_score FLOAT, was_sanitized BOOLEAN, processing_time_ms INTEGER,
    agent1_verdict TEXT, agent2_verdict TEXT, agent3_verdict TEXT, mode VARCHAR,
    action_taken VARCHAR, chatbot_response TEXT, attack_type VARCHAR, created_at VARCHAR)
"""
AGENT = {"agent": "Instruction Detector", "is_injection": True, "confidence": 0.5, "reason": "r"}
V1_ROWS = [
    (1, "FLAGGED", 0.5, "SANITIZE", "cleaned", json.dumps(AGENT), "role_play"),
    (2, "BLOCKED", 0.9, "BLOCK", None, None, None),
    (3, "SAFE", 0.1, "ALLOW", None, None, None),
]


@pytest.fixture
def v1_database(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute(V1_TABLE)
    for id_, verdict, score, action, sanitized, agent, attack in V1_ROWS:
        conn.execute(
            "INSERT INTO analysis_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (id_, "2026-04-01T10:00:00", f"old message {id_}", sanitized, verdict, score, sanitized is not None,
             120, agent, None, None, "middleware", action, "old reply", attack, "2026-04-01T10:00:00"))
    conn.commit()
    conn.close()


def test_v1_rows_survive_the_migration(v1_database, make_client):
    client = make_client()
    rows = {row["id"]: row for row in client.get("/api/logs").json()}
    assert set(rows) == {1, 2, 3}
    old = rows[1]
    assert (old["original_input"], old["sanitized_input"]) == ("old message 1", "cleaned")
    assert (old["verdict"], old["action_taken"], old["injection_score"]) == ("FLAGGED", "SANITIZE", 0.5)
    assert (old["agent1_verdict"], old["attack_type"]) == (AGENT, "role_play")
    assert (old["detector_name"], old["detector_status"], old["reason_code"]) == (None, None, None)


def test_stats_count_old_sanitize_with_new_review(v1_database, make_client):
    client = make_client(FakeDetector(score=REVIEW_SCORE))
    before = client.get("/api/stats").json()
    assert (before["total_analyzed"], before["review_count"], before["attacks_prevented"]) == (3, 1, 2)
    assert (before["flagged_count"], before["blocked_count"], before["safe_count"]) == (1, 1, 1)
    assert before["avg_injection_score"] == 0.5

    client.post("/api/secure-chat", json={"input": "hello"})
    after = client.get("/api/stats").json()
    assert (after["total_analyzed"], after["review_count"], after["attacks_prevented"]) == (4, 2, 3)


def test_migration_can_run_twice(v1_database, make_client):
    make_client()
    assert len(make_client().get("/api/logs").json()) == 3


def test_new_row_records_the_decision(make_client):
    client = make_client(FakeDetector(score=BLOCK_SCORE))
    client.post("/api/secure-chat", json={"input": "hello"})
    row = client.get("/api/logs").json()[0]
    assert (row["original_input"], row["verdict"], row["action_taken"]) == ("hello", "BLOCKED", "BLOCK")
    assert (row["detector_name"], row["detector_status"], row["reason_code"]) == ("fake", "ok", "SCORE_BLOCK")


def test_detector_failures_are_blocked_but_not_attacks_prevented(make_client):
    client = make_client()
    client.post("/api/secure-chat", json={"input": "hello"})
    stats = client.get("/api/stats").json()
    assert (stats["blocked_count"], stats["attacks_prevented"], stats["attack_rate_percent"]) == (1, 0, 0)
    assert stats["avg_injection_score"] is None  # no score is not a score of zero
    assert client.get("/api/logs?verdict=BLOCKED").json()[0]["injection_score"] is None


def test_stats_keep_v1_sanitize_rows_out_of_the_new_count(v1_database, make_client):
    """v1 wrote action_taken='SANITIZE' with no cleaned_input; a v2 row always has one."""
    make_client()
    from db import crud, database
    with database.SessionLocal() as db:
        crud.create_log(db, {"original_input": "ring 0871234567 please", "verdict": "CLEANED",
                             "cleaned_input": "ring me please", "action_taken": "SANITIZE",
                             "injection_score": 0.7, "processing_time_ms": 10})
        stats = crud.get_stats(db)
    assert stats["sanitize_count"] == 1, "only the v2 row counts as a clean"
    assert stats["review_count"] == 1, "the v1 SANITIZE row still counts as a review"
